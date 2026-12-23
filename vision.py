"""Backward-compatible facade over engine/* for existing callers and tests."""
from engine import (
    DATA_DIR as DATA,
    MODEL_DIR as MODELS,
    VisionPipeline as Pipeline,
    Writer,
    frames,
    open_source,
    process_video,
)

MODEL_NAMES = {
    "YOLO11 nano (fastest)": "yolo11n.pt",
    "YOLO11 small (more accurate)": "yolo11s.pt",
    "YOLO11 medium (high accuracy)": "yolo11m.pt",
    "YOLO11 nano segmentation": "yolo11n-seg.pt",
    "YOLO11 nano classification": "yolo11n-cls.pt",
}
MIN_HITS = 3

__all__ = ["DATA", "MODELS", "MODEL_NAMES", "MIN_HITS", "Pipeline", "Writer", "frames", "open_source", "process_video"]
