"""Model registry, hardware detection, caching, benchmarking, and custom training."""
from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import psutil
import torch
import yaml

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
DATASET_DIR = DATA_DIR / "datasets"
for _d in (DATA_DIR / "uploads", DATA_DIR / "outputs", DATA_DIR / "exports", MODEL_DIR, DATASET_DIR):
    _d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing a supported YOLO model."""

    key: str
    filename: str
    task: str  # detect | segment | classify
    family: str
    size_mb: float
    cpu_tier: str
    description: str


MODEL_CATALOG: dict[str, ModelSpec] = {
    "yolo11n.pt": ModelSpec(
        key="yolo11n.pt",
        filename="yolo11n.pt",
        task="detect",
        family="YOLO11",
        size_mb=5.4,
        cpu_tier="Fast (CPU baseline)",
        description="YOLO11 Nano detection — fastest on CPU, ideal for real-time tracking.",
    ),
    "yolo11s.pt": ModelSpec(
        key="yolo11s.pt",
        filename="yolo11s.pt",
        task="detect",
        family="YOLO11",
        size_mb=18.4,
        cpu_tier="Balanced",
        description="YOLO11 Small detection — higher recall on small/occluded objects.",
    ),
    "yolo11m.pt": ModelSpec(
        key="yolo11m.pt",
        filename="yolo11m.pt",
        task="detect",
        family="YOLO11",
        size_mb=38.8,
        cpu_tier="Heavy (GPU recommended)",
        description="YOLO11 Medium detection — high accuracy for crowded scenes.",
    ),
    "yolov8n.pt": ModelSpec(
        key="yolov8n.pt",
        filename="yolov8n.pt",
        task="detect",
        family="YOLOv8",
        size_mb=6.2,
        cpu_tier="Fast (CPU baseline)",
        description="YOLOv8 Nano detection — proven lightweight baseline.",
    ),
    "yolov8s.pt": ModelSpec(
        key="yolov8s.pt",
        filename="yolov8s.pt",
        task="detect",
        family="YOLOv8",
        size_mb=21.5,
        cpu_tier="Balanced",
        description="YOLOv8 Small detection — strong general-purpose detector.",
    ),
    "yolo11n-seg.pt": ModelSpec(
        key="yolo11n-seg.pt",
        filename="yolo11n-seg.pt",
        task="segment",
        family="YOLO11-Seg",
        size_mb=5.9,
        cpu_tier="Fast (CPU baseline)",
        description="YOLO11 Nano instance segmentation — pixel masks + tracking.",
    ),
    "yolo11s-seg.pt": ModelSpec(
        key="yolo11s-seg.pt",
        filename="yolo11s-seg.pt",
        task="segment",
        family="YOLO11-Seg",
        size_mb=19.7,
        cpu_tier="Balanced",
        description="YOLO11 Small instance segmentation — cleaner masks on complex scenes.",
    ),
    "yolo11n-cls.pt": ModelSpec(
        key="yolo11n-cls.pt",
        filename="yolo11n-cls.pt",
        task="classify",
        family="YOLO11-Cls",
        size_mb=5.5,
        cpu_tier="Fast (CPU baseline)",
        description="YOLO11 Nano image classification — full-frame scene/object classification.",
    ),
}


def detect_hardware() -> dict[str, Any]:
    """Inspect CPU, RAM, and GPU acceleration availability."""
    mem = psutil.virtual_memory()
    cuda_ok = torch.cuda.is_available()
    mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else ("Apple MPS" if mps_ok else None)
    device = "cuda:0" if cuda_ok else ("mps" if mps_ok else "cpu")
    cpu_cores = os.cpu_count() or 4
    if device == "cpu":
        torch.set_num_threads(max(1, min(cpu_cores, 8)))
    return {
        "device": device,
        "cuda_available": cuda_ok,
        "mps_available": mps_ok,
        "gpu_name": gpu_name,
        "cpu_cores": cpu_cores,
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "ram_available_gb": round(mem.available / (1024**3), 2),
        "ram_percent": round(mem.percent, 1),
        "recommended_imgsz": 640 if cuda_ok else 480,
    }


def list_available_models() -> list[dict[str, Any]]:
    """Return catalog models plus any custom .pt/.onnx weights found in MODEL_DIR."""
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for key, spec in MODEL_CATALOG.items():
        local_path = MODEL_DIR / spec.filename
        d = asdict(spec)
        d["local_exists"] = local_path.exists()
        d["is_custom"] = False
        d["path"] = str(local_path)
        items.append(d)
        seen.add(spec.filename)

    for p in sorted(MODEL_DIR.glob("*")):
        if p.suffix.lower() in {".pt", ".onnx"} and p.name not in seen:
            size_mb = round(p.stat().st_size / (1024**2), 2)
            task = "segment" if "-seg" in p.stem else ("classify" if "-cls" in p.stem else "detect")
            items.append(
                {
                    "key": p.name,
                    "filename": p.name,
                    "task": task,
                    "family": "Custom",
                    "size_mb": size_mb,
                    "cpu_tier": "Custom weights",
                    "description": f"Custom local model ({p.suffix.upper()}, {size_mb} MB).",
                    "local_exists": True,
                    "is_custom": True,
                    "path": str(p),
                }
            )
    return items


def resolve_model_path(model_name_or_path: str) -> str:
    """Resolve a model filename or path into a loadable path inside MODEL_DIR."""
    p = Path(model_name_or_path)
    if p.exists():
        return str(p)
    candidate = MODEL_DIR / model_name_or_path
    return str(candidate)


class ModelManager:
    """Thread-safe LRU cache for loaded YOLO models to avoid duplicate RAM usage."""

    def __init__(self, max_models: int = 2):
        self._max_models = max(1, max_models)
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def load(self, model_name_or_path: str) -> Any:
        from ultralytics import YOLO

        resolved = resolve_model_path(model_name_or_path)
        with self._lock:
            if resolved in self._cache:
                self._cache.move_to_end(resolved)
                return self._cache[resolved]
            try:
                model = YOLO(resolved)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load model '{model_name_or_path}'. "
                    f"Ensure internet access for first-time download or place weights in {MODEL_DIR}/. ({exc})"
                ) from exc
            self._cache[resolved] = model
            while len(self._cache) > self._max_models:
                self._cache.popitem(last=False)
            return model

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    def loaded_keys(self) -> list[str]:
        with self._lock:
            return list(self._cache.keys())


MODEL_MANAGER = ModelManager(max_models=2)


def get_model_classes(model_name_or_path: str) -> dict[int, str]:
    """Return {class_id: class_name} for the given model."""
    model = MODEL_MANAGER.load(model_name_or_path)
    names = getattr(model, "names", None) or {}
    return {int(k): str(v) for k, v in names.items()}


def infer_task(model: Any, model_name: str = "") -> str:
    """Detect whether a loaded YOLO model performs detect, segment, or classify."""
    task = getattr(model, "task", None)
    if task in {"detect", "segment", "classify"}:
        return str(task)
    lower = model_name.lower()
    if "-seg" in lower:
        return "segment"
    if "-cls" in lower:
        return "classify"
    return "detect"


def benchmark_model(
    model_name: str,
    frames: list[np.ndarray],
    conf: float = 0.35,
    iou: float = 0.50,
    imgsz: int = 480,
    device: str | None = None,
) -> dict[str, Any]:
    """Benchmark a model on a sequence of BGR frames (FPS, latency percentiles, RAM, detections)."""
    if not frames:
        raise ValueError("At least one frame is required for benchmarking.")
    hw = detect_hardware()
    target_device = device or hw["device"]
    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss / (1024**2)

    t_load0 = time.perf_counter()
    model = MODEL_MANAGER.load(model_name)
    load_ms = (time.perf_counter() - t_load0) * 1000
    task = infer_task(model, model_name)

    # Warmup pass
    _ = model.predict(frames[0], conf=conf, iou=iou, imgsz=imgsz, device=target_device, verbose=False)

    latencies: list[float] = []
    det_counts: list[int] = []
    confs: list[float] = []

    t_total0 = time.perf_counter()
    for frame in frames:
        t0 = time.perf_counter()
        res = model.predict(frame, conf=conf, iou=iou, imgsz=imgsz, device=target_device, verbose=False)[0]
        latencies.append((time.perf_counter() - t0) * 1000)
        if task == "classify" and res.probs is not None:
            det_counts.append(1)
            confs.append(float(res.probs.top1conf))
        elif res.boxes is not None:
            det_counts.append(len(res.boxes))
            if len(res.boxes):
                confs.extend(res.boxes.conf.tolist())
        else:
            det_counts.append(0)
    total_s = max(1e-6, time.perf_counter() - t_total0)
    rss_after = proc.memory_info().rss / (1024**2)

    arr = np.array(latencies, dtype=np.float64)
    return {
        "model": model_name,
        "task": task,
        "device": target_device,
        "imgsz": imgsz,
        "frames_tested": len(frames),
        "load_ms": round(load_ms, 1),
        "fps": round(len(frames) / total_s, 2),
        "mean_ms": round(float(arr.mean()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "min_ms": round(float(arr.min()), 2),
        "max_ms": round(float(arr.max()), 2),
        "ram_mb": round(rss_after, 1),
        "ram_delta_mb": round(max(0.0, rss_after - rss_before), 1),
        "total_detections": int(sum(det_counts)),
        "avg_detections_per_frame": round(float(np.mean(det_counts)), 2),
        "avg_confidence": round(float(np.mean(confs)), 3) if confs else 0.0,
    }


def inspect_dataset(dataset_root: str | Path) -> dict[str, Any]:
    """Inspect a YOLO-formatted dataset directory and return structure & class stats."""
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {root}")
    yaml_candidates = list(root.glob("*.yaml")) + list(root.glob("*.yml"))
    if not yaml_candidates:
        raise ValueError("No data.yaml / dataset YAML file found in dataset directory.")
    yaml_path = yaml_candidates[0]
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    names = cfg.get("names", {})
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    splits: dict[str, dict[str, int]] = {}
    for split in ("train", "val", "test"):
        split_val = cfg.get(split)
        if not split_val:
            continue
        img_dir = Path(split_val)
        if not img_dir.is_absolute():
            img_dir = (root / split_val).resolve()
        images = [p for p in img_dir.rglob("*") if p.suffix.lower() in img_exts] if img_dir.exists() else []
        lbl_dir = Path(str(img_dir).replace("images", "labels"))
        labels = list(lbl_dir.rglob("*.txt")) if lbl_dir.exists() else []
        splits[split] = {"images": len(images), "labels": len(labels)}

    return {
        "yaml_path": str(yaml_path),
        "classes": names,
        "num_classes": len(names),
        "splits": splits,
    }


def train_custom_model(
    data_yaml: str | Path,
    base_model: str = "yolo11n.pt",
    epochs: int = 10,
    imgsz: int = 480,
    batch: int = 8,
    project_name: str = "custom_run",
    on_epoch: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run an optional YOLO training workflow with safe CPU/16GB RAM defaults."""
    hw = detect_hardware()
    model = MODEL_MANAGER.load(base_model)
    save_dir = MODEL_DIR / "training" / project_name

    if on_epoch is not None:
        def _cb(trainer: Any) -> None:
            metrics = {k: round(float(v), 4) for k, v in (trainer.metrics or {}).items() if isinstance(v, (int, float))}
            on_epoch(int(trainer.epoch) + 1, int(trainer.epochs), metrics)

        model.add_callback("on_fit_epoch_end", _cb)

    results = model.train(
        data=str(data_yaml),
        epochs=int(epochs),
        imgsz=int(imgsz),
        batch=int(batch),
        device=hw["device"],
        project=str(MODEL_DIR / "training"),
        name=project_name,
        exist_ok=True,
        workers=0 if os.name == "nt" else 2,
        verbose=False,
    )

    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"
    metrics_dict = {}
    if hasattr(results, "results_dict"):
        metrics_dict = {
            str(k): round(float(v), 4)
            for k, v in results.results_dict.items()
            if isinstance(v, (int, float))
        }
    return {
        "best_weights": str(best_pt) if best_pt.exists() else (str(last_pt) if last_pt.exists() else None),
        "save_dir": str(save_dir),
        "device": hw["device"],
        "metrics": metrics_dict,
    }
