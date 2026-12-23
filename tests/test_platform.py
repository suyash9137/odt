"""Automated test suite for Sightline AI Vision Intelligence Platform."""
from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

# Ensure tests run cleanly even without a local PostgreSQL daemon
os.environ.setdefault("VISION_ALLOW_SQLITE_FALLBACK", "1")

import db
from engine import (
    AnalyticsConfig,
    AnalyticsEngine,
    PolygonZone,
    VirtualLine,
    VisionPipeline,
    benchmark_model,
    export_analytics_report,
    export_detections_csv,
    export_session_json,
    open_source,
    process_images_batch,
    process_video,
)


def test_invalid_media_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a valid video")
    try:
        open_source(str(bad))
        raise AssertionError("Expected ValueError for invalid video")
    except ValueError:
        pass


def test_analytics_zones_lines_speed_events_heatmap() -> None:
    cfg = AnalyticsConfig(
        min_hits=2,
        disappear_frames=3,
        count_alert_threshold=2,
        pixels_per_meter=20.0,
        lines=[VirtualLine(name="Mid", p1=(0.5, 0.0), p2=(0.5, 1.0))],
        zones=[PolygonZone(name="RestrictedVault", points=[(0.4, 0.2), (0.8, 0.2), (0.8, 0.8), (0.4, 0.8)], restricted=True)],
    )
    eng = AnalyticsEngine(cfg, fps_hint=10.0)
    shape = (100, 100)

    # Frame 1..5: track 1 moves left-to-right across x=50 into RestrictedVault; track 2 stays at (20, 20)
    xs = [30, 45, 55, 65, 70]
    for i, x in enumerate(xs):
        dets = [
            {"track_id": 1, "label": "person", "conf": 0.9, "bbox": (x - 5, 45, x + 5, 55)},
            {"track_id": 2, "label": "backpack", "conf": 0.8, "bbox": (15, 15, 25, 25)},
        ]
        eng.update(shape, dets, timestamp_sec=i * 0.1)

    # Frames 6..9: track 1 disappears
    for i in range(5, 9):
        eng.update(shape, [{"track_id": 2, "label": "backpack", "conf": 0.8, "bbox": (15, 15, 25, 25)}], timestamp_sec=i * 0.1)

    s = eng.summary(elapsed_sec=0.9, infer_total_ms=90.0)
    assert s["lines"]["Mid"]["entry"] == 1
    assert s["zones"]["RestrictedVault"]["total_entries"] == 1
    assert s["zones"]["RestrictedVault"]["avg_dwell_sec"] > 0
    assert s["speed"]["measurement_mode"] == "calibrated_estimate"
    assert any(ev["event_type"] == "restricted_access" for ev in eng.events)
    assert any(ev["event_type"] == "count_threshold" for ev in eng.events)
    assert any(ev["event_type"] == "object_disappeared" and ev["track_id"] == 1 for ev in eng.events)

    hm = eng.render_heatmap_image()
    assert hm is not None and hm.shape == (100, 100, 3)


def test_detection_tracking_and_exports(tmp_path: Path) -> None:
    out_mp4 = tmp_path / "tracked.mp4"
    pipe = VisionPipeline(model="yolo11n.pt", conf=0.35, iou=0.5, buffer=60, imgsz=480, tracker_type="bytetrack")
    summary = process_video("samples/sample.mp4", out_mp4, pipe)

    assert summary["frames"] == 75
    assert summary["unique"].get("person", 0) >= 2
    assert summary["unique"].get("bus", 0) >= 1
    persistent = {tid for tid, n in pipe.hits.items() if n > 50}
    assert len(persistent) >= 3, f"Expected persistent IDs, got {pipe.hits}"

    cap = cv2.VideoCapture(str(out_mp4))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 75
    cap.release()

    # Exports
    csv_p = export_detections_csv(pipe.analytics.detection_rows, tmp_path / "dets.csv")
    json_p = export_session_json(summary, pipe.analytics.events, pipe.analytics.density_history, {"source": "sample.mp4"}, tmp_path / "sess.json")
    rep_p = export_analytics_report(summary, pipe.analytics.events, {"source": "sample.mp4", "model": "yolo11n.pt"}, tmp_path / "rep.md")

    assert csv_p.exists() and len(list(csv.reader(csv_p.open(encoding="utf-8")))) > 10
    parsed_json = json.loads(json_p.read_text(encoding="utf-8"))
    assert parsed_json["summary"]["frames"] == 75
    assert "Vision Intelligence Report" in rep_p.read_text(encoding="utf-8")


def test_botsort_and_image_batch_and_benchmark(tmp_path: Path) -> None:
    cap, first = open_source("samples/sample.mp4")
    img_p = tmp_path / "frame0.jpg"
    cv2.imwrite(str(img_p), first)
    cap.release()

    # BoT-SORT on short clip
    pipe_bot = VisionPipeline(model="yolo11n.pt", tracker_type="botsort", imgsz=320)
    out_bot = tmp_path / "bot.mp4"
    s_bot = process_video("samples/sample.mp4", out_bot, pipe_bot, max_frames=8)
    assert s_bot["frames"] == 8

    # Image & batch detection
    ann, istats = pipe_bot.process_image(first)
    assert ann.shape == first.shape and istats["total"] >= 1
    batch_res = process_images_batch([img_p], tmp_path / "batch_out", pipe_bot)
    assert len(batch_res) == 1 and batch_res[0]["status"] == "complete"

    # Benchmark
    bench = benchmark_model("yolo11n.pt", [first, first, first], imgsz=320)
    assert bench["fps"] > 0 and bench["mean_ms"] > 0 and bench["frames_tested"] == 3


def test_database_crud_and_search() -> None:
    rid = db.save(
        events=[{"timestamp_sec": 0.5, "frame_idx": 12, "event_type": "zone_entry", "severity": "warning", "message": "test event"}],
        kind="video",
        source="pytest_sample.mp4",
        model="yolo11n.pt",
        tracker_type="bytetrack",
        conf=0.35,
        iou=0.5,
        imgsz=480,
        status="complete",
        summary={"frames": 75, "total": 4, "avg_ms": 25.0},
    )
    found = db.history(search="pytest_sample")
    assert any(r.id == rid and len(r.events) == 1 for r in found)

    cid = db.save_model_config(name="pytest_cfg", model_path="yolo11n.pt", conf=0.4, iou=0.5, imgsz=480)
    assert any(c.id == cid for c in db.list_model_configs())
    db.delete_model_config(cid)

    zid = db.save_zone_preset("pytest_zone", {"zones": []})
    assert any(z.id == zid for z in db.list_zone_presets())
    db.delete_zone_preset(zid)

    db.delete(rid)
    assert db.get_session(rid) is None
