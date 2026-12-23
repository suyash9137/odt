"""Export utilities for CSV, JSON, and formatted analytics reports."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def export_detections_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write per-frame detection & tracking records to CSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "frame",
        "timestamp_sec",
        "track_id",
        "label",
        "conf",
        "x1",
        "y1",
        "x2",
        "y2",
        "speed_px_s",
        "heading",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return out


def export_session_json(
    summary: dict[str, Any],
    events: list[dict[str, Any]],
    density_history: list[dict[str, Any]],
    metadata: dict[str, Any],
    path: str | Path,
) -> Path:
    """Write complete session analytics and event timeline to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata,
        "summary": summary,
        "events": events,
        "density_history": density_history,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def export_analytics_report(
    summary: dict[str, Any],
    events: list[dict[str, Any]],
    metadata: dict[str, Any],
    path: str | Path,
) -> Path:
    """Generate a human-readable Markdown analytics report."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    speed_mode = summary.get("speed", {}).get("measurement_mode", "pixel_measured")
    lines = [
        f"# Vision Intelligence Report — {metadata.get('source', 'Session')}",
        "",
        f"- **Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Model:** `{metadata.get('model', 'N/A')}` | **Tracker:** `{metadata.get('tracker_type', 'bytetrack')}`",
        f"- **Frames:** {summary.get('frames', 0)} | **Avg Inference:** {summary.get('avg_ms', 0)} ms | **Throughput:** {summary.get('fps', 0)} FPS",
        f"- **Unique Confirmed Objects:** {summary.get('total', 0)}",
        "",
        "## Class Breakdown",
    ]
    unique = summary.get("unique", {})
    if unique:
        for cls_name, cnt in unique.items():
            peak = summary.get("peak", {}).get(cls_name, cnt)
            lines.append(f"- **{cls_name}**: {cnt} unique (peak in frame: {peak})")
    else:
        lines.append("- No confirmed objects.")

    lines.extend(["", "## Virtual Line Crossings"])
    for lname, counts in summary.get("lines", {}).items():
        lines.append(f"- **{lname}**: Entry={counts.get('entry', 0)}, Exit={counts.get('exit', 0)}")

    lines.extend(["", "## Zone Dwell & Occupancy"])
    zones = summary.get("zones", {})
    if zones:
        for zname, zdata in zones.items():
            tag = " [RESTRICTED]" if zdata.get("restricted") else ""
            lines.append(
                f"- **{zname}{tag}**: Entries={zdata.get('total_entries', 0)}, "
                f"Avg Dwell={zdata.get('avg_dwell_sec', 0)}s (measured), "
                f"Max Dwell={zdata.get('max_dwell_sec', 0)}s (measured)"
            )
    else:
        lines.append("- No polygon zones configured.")

    lines.extend(
        [
            "",
            "## Speed & Direction",
            f"- **Mode:** `{speed_mode}` "
            + (
                "(Calibrated real-world km/h & m/s are **estimates** from pixels-per-meter)"
                if speed_mode == "calibrated_estimate"
                else "(Uncalibrated: pixel/sec and cardinal direction are **measured** in image space)"
            ),
            "",
            f"## Events & Alerts ({len(events)} total)",
        ]
    )
    for ev in events[:100]:
        lines.append(
            f"- `[{ev.get('timestamp_sec', 0):.2f}s | F{ev.get('frame_idx', 0)}]` "
            f"**{ev.get('severity', 'info').upper()}** ({ev.get('event_type')}): {ev.get('message')}"
        )

    out.write_text("\n".join(lines), encoding="utf-8")
    return out
