"""Multi-object tracker configuration (ByteTrack & BoT-SORT) for Ultralytics YOLO."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import yaml

from .models import DATA_DIR


@dataclass
class TrackerConfig:
    """Configurable tracking parameters for occlusion, crowded scenes, and fast motion."""

    tracker_type: str = "bytetrack"  # "bytetrack" | "botsort"
    track_high_thresh: float = 0.35
    track_low_thresh: float = 0.10
    new_track_thresh: float = 0.35
    track_buffer: int = 60
    match_thresh: float = 0.80
    fuse_score: bool = True
    # BoT-SORT specific
    gmc_method: str = "sparseOptFlow"  # "sparseOptFlow" | "orb" | "none"
    proximity_thresh: float = 0.50
    appearance_thresh: float = 0.25
    with_reid: bool = False

    def normalized_type(self) -> str:
        t = self.tracker_type.strip().lower()
        return "botsort" if t in {"botsort", "bot-sort", "bot_sort"} else "bytetrack"

    def to_yaml_dict(self) -> dict:
        ttype = self.normalized_type()
        base = {
            "tracker_type": ttype,
            "track_high_thresh": round(float(self.track_high_thresh), 3),
            "track_low_thresh": round(float(self.track_low_thresh), 3),
            "new_track_thresh": round(float(self.new_track_thresh), 3),
            "track_buffer": int(self.track_buffer),
            "match_thresh": round(float(self.match_thresh), 3),
            "fuse_score": bool(self.fuse_score),
        }
        if ttype == "botsort":
            base.update(
                {
                    "gmc_method": self.gmc_method,
                    "proximity_thresh": round(float(self.proximity_thresh), 3),
                    "appearance_thresh": round(float(self.appearance_thresh), 3),
                    "with_reid": bool(self.with_reid),
                }
            )
        return base

    def write_yaml(self) -> Path:
        ttype = self.normalized_type()
        cfg_dir = DATA_DIR / "tracker_configs"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        name = f"{ttype}_buf{self.track_buffer}_hi{int(self.track_high_thresh * 100)}_m{int(self.match_thresh * 100)}.yaml"
        path = cfg_dir / name
        path.write_text(yaml.safe_dump(self.to_yaml_dict(), sort_keys=False), encoding="utf-8")
        return path
