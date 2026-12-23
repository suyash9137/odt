"""Intelligent video analytics: zones, virtual lines, dwell time, speed, crowd density, events, heatmaps."""
from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field, asdict
from typing import Any

import cv2
import numpy as np


@dataclass
class VirtualLine:
    """Normalized (0..1) virtual line for entry/exit counting."""

    name: str = "Main Line"
    p1: tuple[float, float] = (0.5, 0.0)
    p2: tuple[float, float] = (0.5, 1.0)
    entry_label: str = "A->B"
    exit_label: str = "B->A"


@dataclass
class PolygonZone:
    """Normalized (0..1) polygon detection zone with optional restricted-area alerting."""

    name: str = "Zone A"
    points: list[tuple[float, float]] = field(
        default_factory=lambda: [(0.15, 0.15), (0.45, 0.15), (0.45, 0.85), (0.15, 0.85)]
    )
    restricted: bool = False
    color: tuple[int, int, int] = (255, 194, 61)  # BGR or RGB handled cleanly


@dataclass
class AnalyticsConfig:
    """Configuration for spatial analytics, alerts, and camera calibration."""

    min_hits: int = 3
    trail_length: int = 30
    disappear_frames: int = 30
    crowd_threshold: int = 8
    count_alert_threshold: int = 10
    pixels_per_meter: float = 0.0  # 0.0 = uncalibrated (pixel measurements only)
    heatmap_decay: float = 0.995
    lines: list[VirtualLine] = field(default_factory=lambda: [VirtualLine()])
    zones: list[PolygonZone] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_hits": self.min_hits,
            "trail_length": self.trail_length,
            "disappear_frames": self.disappear_frames,
            "crowd_threshold": self.crowd_threshold,
            "count_alert_threshold": self.count_alert_threshold,
            "pixels_per_meter": self.pixels_per_meter,
            "lines": [asdict(l) for l in self.lines],
            "zones": [asdict(z) for z in self.zones],
        }


def _ccw(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_cross(
    p_prev: tuple[float, float],
    p_curr: tuple[float, float],
    l1: tuple[float, float],
    l2: tuple[float, float],
) -> str | None:
    """Return 'a_to_b' or 'b_to_a' if segment p_prev->p_curr crosses l1->l2, else None."""
    d1 = _ccw(l1, l2, p_prev)
    d2 = _ccw(l1, l2, p_curr)
    if (d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0):
        d3 = _ccw(p_prev, p_curr, l1)
        d4 = _ccw(p_prev, p_curr, l2)
        if (d3 >= 0 and d4 <= 0) or (d3 <= 0 and d4 >= 0):
            return "a_to_b" if d1 > 0 else "b_to_a"
    return None


def _heading_cardinal(dx: float, dy: float) -> str:
    if math.hypot(dx, dy) < 2.0:
        return "still"
    angle = (math.degrees(math.atan2(dy, dx)) + 360.0) % 360.0
    dirs = ["E", "SE", "S", "SW", "W", "NW", "N", "NE"]
    return dirs[int((angle + 22.5) // 45) % 8]


class AnalyticsEngine:
    """Stateful per-session spatial and temporal analytics engine."""

    def __init__(self, config: AnalyticsConfig | None = None, fps_hint: float = 25.0):
        self.cfg = config or AnalyticsConfig()
        self.fps_hint = max(1.0, float(fps_hint))

        self.frames = 0
        self.hits: Counter[int] = Counter()
        self.labels: dict[int, str] = {}
        self.first_pos: dict[int, tuple[int, int]] = {}
        self.last_pos: dict[int, tuple[int, int]] = {}
        self.last_seen_frame: dict[int, int] = {}
        self.confirmed_ids: set[int] = set()
        self.disappeared_ids: set[int] = set()
        self.trails: dict[int, deque[tuple[int, int]]] = defaultdict(
            lambda: deque(maxlen=self.cfg.trail_length)
        )
        self.total_distance_px: dict[int, float] = defaultdict(float)
        self.track_speed_px_s: dict[int, float] = {}
        self.track_heading: dict[int, str] = {}

        # Virtual line crossings: {line_name: {"entry": int, "exit": int}}
        self.line_counts: dict[str, dict[str, int]] = {
            ln.name: {"entry": 0, "exit": 0} for ln in self.cfg.lines
        }

        # Zone dwell & occupancy
        self.zone_occupancy_now: dict[str, int] = {z.name: 0 for z in self.cfg.zones}
        self.zone_inside_tracks: dict[str, set[int]] = {z.name: set() for z in self.cfg.zones}
        self.zone_dwell_sec: dict[str, dict[int, float]] = {z.name: defaultdict(float) for z in self.cfg.zones}
        self.zone_total_entries: Counter[str] = Counter()

        self.peak_counts: Counter[str] = Counter()
        self.now_counts: Counter[str] = Counter()
        self.events: list[dict[str, Any]] = []
        self.alerts: list[dict[str, Any]] = []
        self._alert_cooldown: dict[str, int] = {}

        self.heatmap: np.ndarray | None = None
        self.frame_shape: tuple[int, int] | None = None  # (h, w)
        self.density_history: list[dict[str, Any]] = []
        self.detection_rows: list[dict[str, Any]] = []

    def _emit_event(
        self,
        frame_idx: int,
        ts_sec: float,
        event_type: str,
        severity: str,
        message: str,
        label: str | None = None,
        track_id: int | None = None,
        zone_name: str | None = None,
        details: dict[str, Any] | None = None,
        is_alert: bool = False,
        cooldown_key: str | None = None,
    ) -> None:
        if cooldown_key:
            last_f = self._alert_cooldown.get(cooldown_key, -9999)
            if frame_idx - last_f < int(self.fps_hint * 2):
                return
            self._alert_cooldown[cooldown_key] = frame_idx

        ev = {
            "frame_idx": frame_idx,
            "timestamp_sec": round(ts_sec, 2),
            "event_type": event_type,
            "severity": severity,
            "label": label,
            "track_id": track_id,
            "zone_name": zone_name,
            "message": message,
            "details": details or {},
        }
        self.events.append(ev)
        if is_alert:
            self.alerts.append(ev)

    def update(
        self,
        frame_shape: tuple[int, int],
        detections: list[dict[str, Any]],
        timestamp_sec: float | None = None,
    ) -> dict[str, Any]:
        """Update analytics with one frame's detections.

        Each detection dict: {track_id: int|None, label: str, conf: float, bbox: (x1, y1, x2, y2)}.
        """
        h, w = frame_shape[:2]
        self.frame_shape = (h, w)
        if self.heatmap is None or self.heatmap.shape != (h, w):
            self.heatmap = np.zeros((h, w), dtype=np.float32)
        else:
            self.heatmap *= self.cfg.heatmap_decay

        self.frames += 1
        ts = float(timestamp_sec) if timestamp_sec is not None else (self.frames - 1) / self.fps_hint
        dt = 1.0 / self.fps_hint

        self.now_counts.clear()
        for z in self.cfg.zones:
            self.zone_occupancy_now[z.name] = 0

        active_ids_this_frame: set[int] = set()
        bbox_area_sum = 0.0
        speeds_this_frame: list[float] = []

        # Precompute pixel polygons
        poly_px: dict[str, np.ndarray] = {}
        for z in self.cfg.zones:
            if len(z.points) >= 3:
                poly_px[z.name] = np.array(
                    [[int(px * w), int(py * h)] for px, py in z.points], dtype=np.int32
                )

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            label = str(det["label"])
            conf = float(det["conf"])
            tid = det.get("track_id")

            self.now_counts[label] += 1
            bbox_area_sum += max(0, x2 - x1) * max(0, y2 - y1)

            # Accumulate heatmap around centroid
            cv2.circle(self.heatmap, (cx, cy), max(8, min(w, h) // 35), 1.0, -1)

            if tid is None:
                continue

            tid = int(tid)
            active_ids_this_frame.add(tid)
            self.hits[tid] += 1
            self.labels[tid] = label
            self.last_seen_frame[tid] = self.frames
            self.disappeared_ids.discard(tid)
            self.first_pos.setdefault(tid, (cx, cy))

            if self.hits[tid] == self.cfg.min_hits and tid not in self.confirmed_ids:
                self.confirmed_ids.add(tid)
                self._emit_event(
                    self.frames,
                    ts,
                    "object_appeared",
                    "info",
                    f"{label} #{tid} entered scene",
                    label=label,
                    track_id=tid,
                )

            prev = self.last_pos.get(tid)
            if prev is not None:
                dx, dy = cx - prev[0], cy - prev[1]
                step_px = math.hypot(dx, dy)
                self.total_distance_px[tid] += step_px
                spd_px_s = step_px / dt
                # Smooth speed with EMA
                old_spd = self.track_speed_px_s.get(tid, spd_px_s)
                self.track_speed_px_s[tid] = 0.7 * old_spd + 0.3 * spd_px_s
                self.track_heading[tid] = _heading_cardinal(dx, dy)
                speeds_this_frame.append(self.track_speed_px_s[tid])

                # Check virtual lines
                for ln in self.cfg.lines:
                    l1 = (ln.p1[0] * w, ln.p1[1] * h)
                    l2 = (ln.p2[0] * w, ln.p2[1] * h)
                    cross = _segments_cross(prev, (cx, cy), l1, l2)
                    if cross == "a_to_b":
                        self.line_counts.setdefault(ln.name, {"entry": 0, "exit": 0})["entry"] += 1
                        self._emit_event(
                            self.frames,
                            ts,
                            "line_crossing",
                            "info",
                            f"{label} #{tid} crossed {ln.name} ({ln.entry_label})",
                            label=label,
                            track_id=tid,
                            zone_name=ln.name,
                            details={"direction": ln.entry_label},
                        )
                    elif cross == "b_to_a":
                        self.line_counts.setdefault(ln.name, {"entry": 0, "exit": 0})["exit"] += 1
                        self._emit_event(
                            self.frames,
                            ts,
                            "line_crossing",
                            "info",
                            f"{label} #{tid} crossed {ln.name} ({ln.exit_label})",
                            label=label,
                            track_id=tid,
                            zone_name=ln.name,
                            details={"direction": ln.exit_label},
                        )

            self.last_pos[tid] = (cx, cy)
            self.trails[tid].append((cx, cy))

            # Check polygon zones
            for z in self.cfg.zones:
                poly = poly_px.get(z.name)
                if poly is None:
                    continue
                inside = cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0
                prev_inside = tid in self.zone_inside_tracks[z.name]
                if inside:
                    self.zone_occupancy_now[z.name] += 1
                    self.zone_dwell_sec[z.name][tid] += dt
                    if not prev_inside:
                        self.zone_inside_tracks[z.name].add(tid)
                        self.zone_total_entries[z.name] += 1
                        sev = "critical" if z.restricted else "warning"
                        etype = "restricted_access" if z.restricted else "zone_entry"
                        self._emit_event(
                            self.frames,
                            ts,
                            etype,
                            sev,
                            f"{label} #{tid} entered {'RESTRICTED ' if z.restricted else ''}zone '{z.name}'",
                            label=label,
                            track_id=tid,
                            zone_name=z.name,
                            is_alert=True,
                            cooldown_key=f"{etype}:{z.name}:{tid}",
                        )
                elif prev_inside:
                    self.zone_inside_tracks[z.name].discard(tid)

            self.detection_rows.append(
                {
                    "frame": self.frames,
                    "timestamp_sec": round(ts, 2),
                    "track_id": tid,
                    "label": label,
                    "conf": round(conf, 3),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "speed_px_s": round(self.track_speed_px_s.get(tid, 0.0), 1),
                    "heading": self.track_heading.get(tid, "still"),
                }
            )

        # Check object disappearances
        for tid in list(self.confirmed_ids):
            if tid not in active_ids_this_frame and tid not in self.disappeared_ids:
                if self.frames - self.last_seen_frame.get(tid, self.frames) >= self.cfg.disappear_frames:
                    self.disappeared_ids.add(tid)
                    for z in self.cfg.zones:
                        self.zone_inside_tracks[z.name].discard(tid)
                    self._emit_event(
                        self.frames,
                        ts,
                        "object_disappeared",
                        "info",
                        f"{self.labels.get(tid, 'object')} #{tid} left scene",
                        label=self.labels.get(tid),
                        track_id=tid,
                    )

        for k, v in self.now_counts.items():
            self.peak_counts[k] = max(self.peak_counts[k], v)

        total_now = sum(self.now_counts.values())
        if total_now >= self.cfg.count_alert_threshold:
            self._emit_event(
                self.frames,
                ts,
                "count_threshold",
                "warning",
                f"Object count ({total_now}) reached threshold ({self.cfg.count_alert_threshold})",
                details={"count": total_now, "threshold": self.cfg.count_alert_threshold},
                is_alert=True,
                cooldown_key="count_threshold",
            )

        coverage = min(1.0, bbox_area_sum / max(1, w * h))
        if total_now == 0:
            density_level = "Empty"
        elif total_now < max(2, self.cfg.crowd_threshold // 2):
            density_level = "Low"
        elif total_now < self.cfg.crowd_threshold:
            density_level = "Moderate"
        else:
            density_level = "High"

        avg_speed_px = float(np.mean(speeds_this_frame)) if speeds_this_frame else 0.0
        self.density_history.append(
            {
                "frame": self.frames,
                "timestamp_sec": round(ts, 2),
                "count": total_now,
                "coverage_pct": round(coverage * 100, 1),
                "density_level": density_level,
                "avg_speed_px_s": round(avg_speed_px, 1),
            }
        )

        return {
            "now": dict(self.now_counts),
            "total_now": total_now,
            "density_level": density_level,
            "coverage_pct": round(coverage * 100, 1),
            "zone_occupancy": dict(self.zone_occupancy_now),
        }

    def movement_summary(self) -> dict[str, int]:
        moves: Counter[str] = Counter()
        for tid, n in self.hits.items():
            if n < self.cfg.min_hits:
                continue
            dx = self.last_pos[tid][0] - self.first_pos[tid][0]
            dy = self.last_pos[tid][1] - self.first_pos[tid][1]
            if max(abs(dx), abs(dy)) < 20:
                moves["still"] += 1
            elif abs(dx) >= abs(dy):
                moves["right" if dx > 0 else "left"] += 1
            else:
                moves["down" if dy > 0 else "up"] += 1
        return dict(moves)

    def dwell_summary(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for z in self.cfg.zones:
            dwells = list(self.zone_dwell_sec.get(z.name, {}).values())
            out[z.name] = {
                "restricted": z.restricted,
                "current_occupancy": self.zone_occupancy_now.get(z.name, 0),
                "total_entries": int(self.zone_total_entries.get(z.name, 0)),
                "avg_dwell_sec": round(float(np.mean(dwells)), 2) if dwells else 0.0,
                "max_dwell_sec": round(float(np.max(dwells)), 2) if dwells else 0.0,
            }
        return out

    def speed_summary(self) -> dict[str, Any]:
        """Return measured pixel speeds and (if calibrated) estimated real-world speeds."""
        calibrated = self.cfg.pixels_per_meter > 0
        ppm = self.cfg.pixels_per_meter
        per_track = []
        for tid in sorted(self.confirmed_ids):
            px_s = self.track_speed_px_s.get(tid, 0.0)
            item: dict[str, Any] = {
                "track_id": tid,
                "label": self.labels.get(tid, "unknown"),
                "measured_px_per_sec": round(px_s, 1),
                "measured_distance_px": round(self.total_distance_px.get(tid, 0.0), 1),
                "direction": self.track_heading.get(tid, "still"),
            }
            if calibrated:
                mps = px_s / ppm
                item["estimated_m_per_sec"] = round(mps, 2)
                item["estimated_kmh"] = round(mps * 3.6, 2)
            per_track.append(item)

        return {
            "measurement_mode": "calibrated_estimate" if calibrated else "pixel_measured",
            "pixels_per_meter": ppm,
            "tracks": per_track,
        }

    def render_heatmap_overlay(self, frame: np.ndarray, alpha: float = 0.45) -> np.ndarray:
        """Blend the accumulated activity heatmap onto a BGR frame."""
        if self.heatmap is None or float(self.heatmap.max()) <= 1e-6:
            return frame
        norm = cv2.normalize(self.heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        blurred = cv2.GaussianBlur(norm, (21, 21), 0)
        colored = cv2.applyColorMap(blurred, cv2.COLORMAP_INFERNO)
        return cv2.addWeighted(frame, 1.0 - alpha, colored, alpha, 0)

    def render_heatmap_image(self) -> np.ndarray | None:
        """Return standalone colorized BGR heatmap image."""
        if self.heatmap is None:
            return None
        norm = cv2.normalize(self.heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        blurred = cv2.GaussianBlur(norm, (25, 25), 0)
        return cv2.applyColorMap(blurred, cv2.COLORMAP_INFERNO)

    def summary(self, elapsed_sec: float = 0.0, infer_total_ms: float = 0.0) -> dict[str, Any]:
        unique = Counter(self.labels[t] for t, n in self.hits.items() if n >= self.cfg.min_hits)
        first_line = next(iter(self.line_counts.values()), {"entry": 0, "exit": 0})
        return {
            "frames": self.frames,
            "fps": round(self.frames / elapsed_sec, 2) if elapsed_sec > 0 else 0.0,
            "avg_ms": round(infer_total_ms / max(1, self.frames), 2),
            "unique": dict(unique),
            "total": int(sum(unique.values())),
            "peak": dict(self.peak_counts),
            "crossed": {
                "left_to_right": first_line["entry"],
                "right_to_left": first_line["exit"],
            },
            "lines": dict(self.line_counts),
            "zones": self.dwell_summary(),
            "movement": self.movement_summary(),
            "speed": self.speed_summary(),
            "events_count": len(self.events),
            "alerts_count": len(self.alerts),
            "density_latest": self.density_history[-1] if self.density_history else {},
        }
