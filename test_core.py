"""Run: python test_core.py  (needs PostgreSQL for the last step)."""
import os, tempfile
from pathlib import Path
import cv2
import db, vision

with tempfile.TemporaryDirectory() as tmp:
    bad = Path(tmp) / "bad.mp4"
    bad.write_bytes(b"not a video")
    try:
        vision.open_source(str(bad))
        raise AssertionError("invalid video accepted")
    except ValueError:
        pass
    out = Path(tmp) / "out.mp4"
    ids = []
    pipe = vision.Pipeline()
    s = vision.process_video("samples/sample.mp4", out, pipe,
                             lambda f, st, p: ids.append(frozenset(pipe.last)))
    assert s["frames"] == 75 and s["unique"].get("person", 0) >= 2 and s["unique"].get("bus") >= 1, s
    early = {t for t, n in pipe.hits.items() if n > 50}
    assert len(early) >= 3, f"IDs not persistent: {pipe.hits}"
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 75
    cap.release()
    rid = db.save(kind="video", source="test", model="yolo11n.pt", conf=0.35, iou=0.5,
                  status="complete", output_path=None, summary=s)
    assert any(r.id == rid and r.summary["frames"] == 75 for r in db.history())
    db.delete(rid)
    print("PASS", s["unique"], s["crossed"], s["movement"], f"{s['avg_ms']:.0f} ms/frame",
          "track hits:", dict(pipe.hits))
