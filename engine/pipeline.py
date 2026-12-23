"""Core VisionPipeline, media I/O, annotation renderer, and background SessionManager."""
from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import imageio_ffmpeg
import numpy as np

from .analytics import AnalyticsConfig, AnalyticsEngine
from .models import MODEL_MANAGER, detect_hardware, infer_task
from .tracker import TrackerConfig


@dataclass
class OverlayOptions:
    """Visual overlay toggles for annotated output."""

    show_boxes: bool = True
    show_labels: bool = True
    show_trails: bool = True
    show_zones: bool = True
    show_lines: bool = True
    show_masks: bool = True
    show_heatmap: bool = False
    heatmap_alpha: float = 0.42
    show_hud: bool = True


def _track_color(tid: int) -> tuple[int, int, int]:
    hsv = np.uint8([[[(tid * 47) % 180, 185, 245]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


class VisionPipeline:
    """Modular detection, segmentation, classification, tracking, and analytics pipeline."""

    def __init__(
        self,
        model: str = "yolo11n.pt",
        conf: float = 0.35,
        iou: float = 0.50,
        buffer: int = 60,
        imgsz: int = 480,
        classes: list[int] | None = None,
        tracker_type: str = "bytetrack",
        match_thresh: float = 0.80,
        gmc_method: str = "sparseOptFlow",
        analytics_config: AnalyticsConfig | None = None,
        fps_hint: float = 25.0,
        device: str | None = None,
        overlays: OverlayOptions | None = None,
    ):
        self.model_name = model
        self.conf = float(conf)
        self.iou = float(iou)
        self.buffer = int(buffer)
        self.imgsz = int(imgsz)
        self.classes = classes or None
        self.hw = detect_hardware()
        self.device = device or self.hw["device"]
        self.overlays = overlays or OverlayOptions()

        self.model = MODEL_MANAGER.load(model)
        self.task = infer_task(self.model, model)

        self.tracker_cfg = TrackerConfig(
            tracker_type=tracker_type,
            track_high_thresh=self.conf,
            track_low_thresh=0.10,
            new_track_thresh=self.conf,
            track_buffer=self.buffer,
            match_thresh=match_thresh,
            gmc_method=gmc_method,
        )
        tracker_yaml = self.tracker_cfg.write_yaml()

        # Low inference conf (0.1) lets ByteTrack/BoT-SORT retain weak boxes during partial occlusion
        infer_conf = self.conf if self.task == "classify" else min(0.10, self.conf)
        self.track_args: dict[str, Any] = {
            "tracker": str(tracker_yaml),
            "persist": True,
            "conf": infer_conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "classes": self.classes,
            "device": self.device,
            "verbose": False,
        }
        self.predict_args: dict[str, Any] = {
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "classes": self.classes,
            "device": self.device,
            "verbose": False,
        }

        self.analytics = AnalyticsEngine(analytics_config, fps_hint=fps_hint)
        self.infer_total_ms = 0.0
        self.started: float | None = None
        self.last_infer_ms = 0.0

    # Expose convenient attributes for backward compatibility with existing code/tests
    @property
    def frames(self) -> int:
        return self.analytics.frames

    @property
    def hits(self):
        return self.analytics.hits

    @property
    def last(self):
        return self.analytics.last_pos

    def _draw_zones_and_lines(self, out: np.ndarray) -> None:
        h, w = out.shape[:2]
        if self.overlays.show_lines:
            for ln in self.analytics.cfg.lines:
                p1 = (int(ln.p1[0] * w), int(ln.p1[1] * h))
                p2 = (int(ln.p2[0] * w), int(ln.p2[1] * h))
                cv2.line(out, p1, p2, (255, 194, 61), 2, cv2.LINE_AA)
                counts = self.analytics.line_counts.get(ln.name, {"entry": 0, "exit": 0})
                mid = ((p1[0] + p2[0]) // 2, max(22, (p1[1] + p2[1]) // 2))
                tag = f"{ln.name}  IN:{counts['entry']} OUT:{counts['exit']}"
                cv2.putText(out, tag, (mid[0] + 6, mid[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 194, 61), 1, cv2.LINE_AA)

        if self.overlays.show_zones:
            overlay = out.copy()
            for z in self.analytics.cfg.zones:
                if len(z.points) < 3:
                    continue
                pts = np.array([[int(px * w), int(py * h)] for px, py in z.points], dtype=np.int32)
                color = (60, 76, 255) if z.restricted else (220, 180, 50)
                cv2.fillPoly(overlay, [pts], color)
                cv2.polylines(out, [pts], True, color, 2, cv2.LINE_AA)
                occ = self.analytics.zone_occupancy_now.get(z.name, 0)
                label = f"{z.name} ({occ})" + (" [RESTRICTED]" if z.restricted else "")
                anchor = (int(pts[0][0]) + 6, max(20, int(pts[0][1]) + 18))
                cv2.putText(out, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.14, out, 0.86, 0, out)

    def _annotate(
        self,
        frame: np.ndarray,
        detections: list[dict[str, Any]],
        masks: list[np.ndarray] | None = None,
        cls_top: list[tuple[str, float]] | None = None,
    ) -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]

        if self.overlays.show_heatmap:
            out = self.analytics.render_heatmap_overlay(out, alpha=self.overlays.heatmap_alpha)

        self._draw_zones_and_lines(out)

        if self.overlays.show_masks and masks:
            mask_overlay = out.copy()
            for idx, m in enumerate(masks):
                tid = detections[idx].get("track_id") if idx < len(detections) else None
                color = _track_color(tid if tid is not None else idx + 1)
                if m.shape[:2] != (h, w):
                    m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
                mask_overlay[m > 0.5] = color
            cv2.addWeighted(mask_overlay, 0.35, out, 0.65, 0, out)

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            tid = det.get("track_id")
            label = det["label"]
            conf = det["conf"]
            color = _track_color(tid if tid is not None else hash(label) % 180)

            if self.overlays.show_boxes:
                cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

            if self.overlays.show_labels:
                prefix = f"#{tid} " if tid is not None else ""
                text = f"{prefix}{label} {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                top = max(y1, th + 8)
                cv2.rectangle(out, (x1, top - th - 8), (x1 + tw + 8, top), color, -1)
                cv2.putText(out, text, (x1 + 4, top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 15, 15), 1, cv2.LINE_AA)

            if self.overlays.show_trails and tid is not None:
                trail = self.analytics.trails.get(tid)
                if trail and len(trail) > 1:
                    cv2.polylines(out, [np.array(trail, dtype=np.int32)], False, color, 2, cv2.LINE_AA)

        if cls_top:
            for i, (cname, cprob) in enumerate(cls_top[:3]):
                cv2.putText(
                    out,
                    f"Top-{i + 1}: {cname} ({cprob:.1%})",
                    (14, 28 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (61, 194, 255),
                    2,
                    cv2.LINE_AA,
                )

        if self.overlays.show_hud:
            elapsed = time.perf_counter() - self.started if self.started else 0.0
            fps = self.analytics.frames / elapsed if elapsed > 0 else 0.0
            hud_text = f"{fps:.1f} FPS | {self.last_infer_ms:.0f} ms | {self.device.upper()}"
            cv2.putText(out, hud_text, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 245, 248), 2, cv2.LINE_AA)

        return out

    def _extract_result(self, result: Any) -> tuple[list[dict[str, Any]], list[np.ndarray], list[tuple[str, float]]]:
        detections: list[dict[str, Any]] = []
        masks_list: list[np.ndarray] = []
        cls_top: list[tuple[str, float]] = []

        if self.task == "classify" and result.probs is not None:
            top5 = result.probs.top5
            top5conf = result.probs.top5conf.tolist()
            for c_idx, prob in zip(top5, top5conf):
                cls_top.append((str(result.names[int(c_idx)]), float(prob)))
            return detections, masks_list, cls_top

        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxys = boxes.xyxy.tolist()
            clss = boxes.cls.int().tolist()
            confs = boxes.conf.tolist()
            tids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(xyxys)
            for xyxy, tid, cls_id, c in zip(xyxys, tids, clss, confs):
                # Filter detections below user confidence threshold when using low-conf tracking
                if tid is None and c < self.conf:
                    continue
                x1, y1, x2, y2 = map(int, xyxy)
                detections.append(
                    {
                        "track_id": int(tid) if tid is not None else None,
                        "label": str(result.names[int(cls_id)]),
                        "conf": float(c),
                        "bbox": (x1, y1, x2, y2),
                    }
                )

        if self.task == "segment" and getattr(result, "masks", None) is not None and result.masks is not None:
            try:
                raw_masks = result.masks.data.cpu().numpy()
                masks_list = [raw_masks[i] for i in range(min(len(raw_masks), len(detections)))]
            except Exception:
                masks_list = []

        return detections, masks_list, cls_top

    def process(self, frame: np.ndarray, timestamp_sec: float | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        """Process one BGR frame with tracking + analytics and return (annotated_frame, stats)."""
        self.started = self.started or time.perf_counter()
        t0 = time.perf_counter()
        if self.task == "classify":
            result = self.model.predict(frame, **self.predict_args)[0]
        else:
            result = self.model.track(frame, **self.track_args)[0]
        ms = (time.perf_counter() - t0) * 1000
        self.last_infer_ms = ms
        self.infer_total_ms += ms

        detections, masks_list, cls_top = self._extract_result(result)
        frame_stats = self.analytics.update(frame.shape[:2], detections, timestamp_sec=timestamp_sec)
        out = self._annotate(frame, detections, masks=masks_list, cls_top=cls_top)

        elapsed = time.perf_counter() - self.started
        stats = self.analytics.summary(elapsed_sec=elapsed, infer_total_ms=self.infer_total_ms)
        stats.update(
            {
                "now": frame_stats["now"],
                "total_now": frame_stats["total_now"],
                "density_level": frame_stats["density_level"],
                "coverage_pct": frame_stats["coverage_pct"],
                "zone_occupancy": frame_stats["zone_occupancy"],
                "infer_ms": round(ms, 2),
                "classification_top": cls_top,
            }
        )
        return out, stats

    def process_image(self, frame: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Run stateless single-image detection/segmentation/classification."""
        t0 = time.perf_counter()
        result = self.model.predict(frame, **self.predict_args)[0]
        ms = (time.perf_counter() - t0) * 1000
        self.last_infer_ms = ms
        detections, masks_list, cls_top = self._extract_result(result)
        out = self._annotate(frame, detections, masks=masks_list, cls_top=cls_top)
        counts: dict[str, int] = {}
        for d in detections:
            counts[d["label"]] = counts.get(d["label"], 0) + 1
        return out, {
            "infer_ms": round(ms, 2),
            "detections": detections,
            "counts": counts,
            "total": len(detections),
            "classification_top": cls_top,
            "task": self.task,
        }

    def summary(self) -> dict[str, Any]:
        elapsed = time.perf_counter() - self.started if self.started else 0.0
        return self.analytics.summary(elapsed_sec=elapsed, infer_total_ms=self.infer_total_ms)


def open_source(source: int | str) -> tuple[cv2.VideoCapture, np.ndarray]:
    """Open a webcam index, video file, or RTSP/HTTP stream and read the first frame."""
    cap = cv2.VideoCapture(source)
    ok, frame = cap.read() if cap.isOpened() else (False, None)
    if not ok or frame is None:
        cap.release()
        if isinstance(source, int):
            raise ValueError(
                "Camera unavailable. Allow camera access, close other apps using it, or try another camera index."
            )
        if isinstance(source, str) and source.lower().startswith(("rtsp://", "http://", "https://")):
            raise ValueError(f"Could not connect to network stream: {source}")
        raise ValueError("This file is not a readable video.")
    return cap, frame


def frames(cap: cv2.VideoCapture, first: np.ndarray):
    """Yield frames starting from an already-read first frame."""
    frame = first
    while frame is not None:
        yield frame
        ok, frame = cap.read()
        if not ok:
            frame = None


class Writer:
    """Browser-playable H.264 MP4 video writer."""

    def __init__(self, path: str | Path, frame: np.ndarray, fps: float):
        h, w = frame.shape[:2]
        self.size = (w - w % 2, h - h % 2)
        self.gen = imageio_ffmpeg.write_frames(
            str(path), self.size, fps=max(1.0, float(fps)), pix_fmt_in="bgr24", macro_block_size=2
        )
        self.gen.send(None)

    def write(self, frame: np.ndarray) -> None:
        self.gen.send(np.ascontiguousarray(frame[: self.size[1], : self.size[0]]))

    def close(self) -> None:
        self.gen.close()


class SessionControl:
    """Thread-safe pause, resume, and stop controls for long-running video processing."""

    def __init__(self) -> None:
        self._pause_evt = threading.Event()
        self._pause_evt.set()  # set = running, clear = paused
        self._stop_evt = threading.Event()

    def pause(self) -> None:
        self._pause_evt.clear()

    def resume(self) -> None:
        self._pause_evt.set()

    def stop(self) -> None:
        self._stop_evt.set()
        self._pause_evt.set()

    @property
    def is_paused(self) -> bool:
        return not self._pause_evt.is_set()

    @property
    def is_stopped(self) -> bool:
        return self._stop_evt.is_set()

    def wait_if_paused(self) -> bool:
        """Block while paused; return False if stopped."""
        while not self._pause_evt.wait(timeout=0.1):
            if self._stop_evt.is_set():
                return False
        return not self._stop_evt.is_set()


def process_video(
    src: str | Path,
    dst: str | Path,
    pipe: VisionPipeline,
    on_frame: Callable[[np.ndarray, dict[str, Any], float], None] | None = None,
    control: SessionControl | None = None,
    start_frame: int = 0,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Process a video file frame-by-frame, writing annotated MP4 output."""
    cap, first = open_source(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    pipe.analytics.fps_hint = max(1.0, float(fps))
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1)

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        ok, jumped = cap.read()
        if ok and jumped is not None:
            first = jumped

    writer = Writer(dst, first, fps)
    processed = 0
    try:
        for frame in frames(cap, first):
            if control and not control.wait_if_paused():
                break
            ts_sec = (start_frame + processed) / fps
            out, stats = pipe.process(frame, timestamp_sec=ts_sec)
            writer.write(out)
            processed += 1
            if on_frame:
                on_frame(out, stats, min(1.0, (start_frame + processed) / total))
            if max_frames is not None and processed >= max_frames:
                break
    finally:
        cap.release()
        writer.close()
    return pipe.summary()


def process_images_batch(
    image_paths: list[str | Path],
    out_dir: str | Path,
    pipe: VisionPipeline,
) -> list[dict[str, Any]]:
    """Run image detection/segmentation/classification across a batch of images."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for p in image_paths:
        src = Path(p)
        img = cv2.imread(str(src))
        if img is None:
            results.append({"source": str(src), "status": "error", "error": "Unreadable image"})
            continue
        annotated, stats = pipe.process_image(img)
        dst = out_root / f"det_{src.stem}.jpg"
        cv2.imwrite(str(dst), annotated)
        results.append(
            {
                "source": src.name,
                "output_path": str(dst),
                "status": "complete",
                **stats,
            }
        )
    return results


@dataclass
class BackgroundSession:
    """State of a background video processing job."""

    session_id: str
    name: str
    src_path: str
    dst_path: str
    model: str
    tracker_type: str
    status: str = "queued"  # queued | running | paused | complete | stopped | error
    progress: float = 0.0
    frames_done: int = 0
    error: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    density_history: list[dict[str, Any]] = field(default_factory=list)
    detection_rows: list[dict[str, Any]] = field(default_factory=list)
    latest_frame_rgb: np.ndarray | None = None
    control: SessionControl = field(default_factory=SessionControl)


class SessionManager:
    """Background worker pool supporting multiple concurrent/queued video sessions."""

    def __init__(self, max_workers: int = 2):
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._sessions: dict[str, BackgroundSession] = {}
        self._lock = threading.Lock()

    def submit_video(
        self,
        name: str,
        src_path: str | Path,
        dst_path: str | Path,
        pipe_factory: Callable[[], VisionPipeline],
        on_complete: Callable[[BackgroundSession], None] | None = None,
    ) -> BackgroundSession:
        sid = uuid.uuid4().hex[:8]
        sess = BackgroundSession(
            session_id=sid,
            name=name,
            src_path=str(src_path),
            dst_path=str(dst_path),
            model="",
            tracker_type="",
        )
        with self._lock:
            self._sessions[sid] = sess

        def _run() -> None:
            try:
                sess.status = "running"
                pipe = pipe_factory()
                sess.model = pipe.model_name
                sess.tracker_type = pipe.tracker_cfg.normalized_type()

                def _cb(out_bgr: np.ndarray, stats: dict[str, Any], frac: float) -> None:
                    sess.progress = frac
                    sess.frames_done = stats["frames"]
                    sess.status = "paused" if sess.control.is_paused else "running"
                    if stats["frames"] % 3 == 1:
                        sess.latest_frame_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)

                summary = process_video(sess.src_path, sess.dst_path, pipe, on_frame=_cb, control=sess.control)
                sess.summary = summary
                sess.events = list(pipe.analytics.events)
                sess.density_history = list(pipe.analytics.density_history)
                sess.detection_rows = list(pipe.analytics.detection_rows)
                sess.status = "stopped" if sess.control.is_stopped else "complete"
                sess.progress = 1.0 if sess.status == "complete" else sess.progress
                if on_complete:
                    on_complete(sess)
            except Exception as exc:
                sess.status = "error"
                sess.error = str(exc)

        self._executor.submit(_run)
        return sess

    def list_sessions(self) -> list[BackgroundSession]:
        with self._lock:
            return list(reversed(list(self._sessions.values())))

    def get(self, session_id: str) -> BackgroundSession | None:
        with self._lock:
            return self._sessions.get(session_id)
