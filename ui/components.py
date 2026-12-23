"""Shared UI controls, session-state helpers, zone/line editor, and persistence."""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import streamlit as st

import db
from engine import (
    DATA_DIR,
    AnalyticsConfig,
    OverlayOptions,
    PolygonZone,
    SessionManager,
    VirtualLine,
    VisionPipeline,
    export_detections_csv,
    export_session_json,
    list_available_models,
)

COCO_QUICK_CLASSES = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "motorcycle": 3,
    "bus": 5,
    "truck": 7,
    "cat": 15,
    "dog": 16,
    "backpack": 24,
    "bottle": 39,
    "cup": 41,
    "chair": 56,
    "laptop": 63,
    "cell phone": 67,
}


@st.cache_resource
def get_session_manager() -> SessionManager:
    return SessionManager(max_workers=2)


def init_state() -> None:
    defaults: dict[str, Any] = {
        "model_name": "yolo11n.pt",
        "tracker_type": "bytetrack",
        "conf": 0.35,
        "iou": 0.50,
        "imgsz": 480,
        "buffer": 60,
        "match_thresh": 0.80,
        "gmc_method": "sparseOptFlow",
        "selected_classes": [],
        "show_boxes": True,
        "show_labels": True,
        "show_trails": True,
        "show_zones": True,
        "show_lines": True,
        "show_masks": True,
        "show_heatmap": False,
        "lines": [
            {"name": "Center Line", "x1": 0.5, "y1": 0.0, "x2": 0.5, "y2": 1.0, "entry_label": "L->R", "exit_label": "R->L"}
        ],
        "zones": [],
        "crowd_threshold": 8,
        "count_alert_threshold": 10,
        "pixels_per_meter": 0.0,
        "latest_analytics": None,
        "benchmark_results": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def build_analytics_config() -> AnalyticsConfig:
    lines = [
        VirtualLine(
            name=ln["name"],
            p1=(float(ln["x1"]), float(ln["y1"])),
            p2=(float(ln["x2"]), float(ln["y2"])),
            entry_label=ln.get("entry_label", "A->B"),
            exit_label=ln.get("exit_label", "B->A"),
        )
        for ln in st.session_state.get("lines", [])
    ]
    zones = [
        PolygonZone(
            name=z["name"],
            points=[(float(px), float(py)) for px, py in z["points"]],
            restricted=bool(z.get("restricted", False)),
        )
        for z in st.session_state.get("zones", [])
    ]
    return AnalyticsConfig(
        crowd_threshold=int(st.session_state.get("crowd_threshold", 8)),
        count_alert_threshold=int(st.session_state.get("count_alert_threshold", 10)),
        pixels_per_meter=float(st.session_state.get("pixels_per_meter", 0.0)),
        lines=lines,
        zones=zones,
    )


def build_overlays() -> OverlayOptions:
    return OverlayOptions(
        show_boxes=bool(st.session_state.get("show_boxes", True)),
        show_labels=bool(st.session_state.get("show_labels", True)),
        show_trails=bool(st.session_state.get("show_trails", True)),
        show_zones=bool(st.session_state.get("show_zones", True)),
        show_lines=bool(st.session_state.get("show_lines", True)),
        show_masks=bool(st.session_state.get("show_masks", True)),
        show_heatmap=bool(st.session_state.get("show_heatmap", False)),
    )


def build_pipeline(fps_hint: float = 25.0) -> VisionPipeline:
    cls_ids = [COCO_QUICK_CLASSES[c] for c in st.session_state.get("selected_classes", []) if c in COCO_QUICK_CLASSES]
    return VisionPipeline(
        model=st.session_state["model_name"],
        conf=float(st.session_state["conf"]),
        iou=float(st.session_state["iou"]),
        buffer=int(st.session_state["buffer"]),
        imgsz=int(st.session_state["imgsz"]),
        classes=cls_ids or None,
        tracker_type=st.session_state["tracker_type"],
        match_thresh=float(st.session_state["match_thresh"]),
        gmc_method=st.session_state["gmc_method"],
        analytics_config=build_analytics_config(),
        fps_hint=fps_hint,
        overlays=build_overlays(),
    )


def sidebar_controls() -> str:
    st.sidebar.markdown("## ◎ SIGHTLINE")
    st.sidebar.caption("AI Vision Intelligence Platform")
    screen = st.sidebar.radio(
        "Workspace",
        [
            "Command Center",
            "Live Vision",
            "Video Intelligence",
            "Analytics",
            "Model Lab",
            "History",
        ],
        label_visibility="collapsed",
    )
    st.sidebar.divider()

    models = list_available_models()
    model_keys = [m["key"] for m in models]
    if st.session_state["model_name"] not in model_keys and model_keys:
        st.session_state["model_name"] = model_keys[0]
    idx = model_keys.index(st.session_state["model_name"]) if st.session_state["model_name"] in model_keys else 0
    st.session_state["model_name"] = st.sidebar.selectbox("Model", model_keys, index=idx)

    st.session_state["tracker_type"] = st.sidebar.selectbox(
        "Tracker", ["bytetrack", "botsort"], index=0 if st.session_state["tracker_type"] == "bytetrack" else 1
    )
    st.session_state["conf"] = st.sidebar.slider("Confidence", 0.10, 0.90, float(st.session_state["conf"]), 0.05)
    st.session_state["iou"] = st.sidebar.slider("IoU Threshold", 0.10, 0.90, float(st.session_state["iou"]), 0.05)
    st.session_state["imgsz"] = st.sidebar.select_slider(
        "Inference Size", [320, 480, 640], value=int(st.session_state["imgsz"])
    )
    st.session_state["buffer"] = st.sidebar.slider(
        "Occlusion Memory (frames)", 10, 150, int(st.session_state["buffer"])
    )
    st.session_state["selected_classes"] = st.sidebar.multiselect(
        "Class Filter (COCO)", list(COCO_QUICK_CLASSES), default=st.session_state["selected_classes"], placeholder="All classes"
    )

    with st.sidebar.expander("Visual Overlays", expanded=False):
        st.session_state["show_boxes"] = st.checkbox("Bounding Boxes", st.session_state["show_boxes"])
        st.session_state["show_labels"] = st.checkbox("ID & Confidence Labels", st.session_state["show_labels"])
        st.session_state["show_trails"] = st.checkbox("Trajectories", st.session_state["show_trails"])
        st.session_state["show_lines"] = st.checkbox("Virtual Lines", st.session_state["show_lines"])
        st.session_state["show_zones"] = st.checkbox("Polygon Zones", st.session_state["show_zones"])
        st.session_state["show_masks"] = st.checkbox("Segmentation Masks", st.session_state["show_masks"])
        st.session_state["show_heatmap"] = st.checkbox("Activity Heatmap", st.session_state["show_heatmap"])

    return screen


def zone_and_line_editor() -> None:
    """Reusable UI for configuring virtual lines, polygon zones, alerts, and camera calibration."""
    with st.expander("Spatial Analytics: Virtual Lines, Polygon Zones, Alerts & Calibration", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Virtual Crossing Line**")
            ln = st.session_state["lines"][0] if st.session_state["lines"] else {
                "name": "Center Line", "x1": 0.5, "y1": 0.0, "x2": 0.5, "y2": 1.0, "entry_label": "L->R", "exit_label": "R->L"
            }
            ln_name = st.text_input("Line Name", value=ln["name"], key="ln_name_in")
            lc1, lc2, lc3, lc4 = st.columns(4)
            x1 = lc1.number_input("X1", 0.0, 1.0, float(ln["x1"]), 0.05, key="ln_x1")
            y1 = lc2.number_input("Y1", 0.0, 1.0, float(ln["y1"]), 0.05, key="ln_y1")
            x2 = lc3.number_input("X2", 0.0, 1.0, float(ln["x2"]), 0.05, key="ln_x2")
            y2 = lc4.number_input("Y2", 0.0, 1.0, float(ln["y2"]), 0.05, key="ln_y2")
            st.session_state["lines"] = [
                {"name": ln_name, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "entry_label": "A->B", "exit_label": "B->A"}
            ]

        with c2:
            st.markdown("**Alert Thresholds & Calibration**")
            a1, a2, a3 = st.columns(3)
            st.session_state["crowd_threshold"] = int(
                a1.number_input("Crowd High >= ", 2, 100, int(st.session_state["crowd_threshold"]))
            )
            st.session_state["count_alert_threshold"] = int(
                a2.number_input("Count Alert >= ", 1, 200, int(st.session_state["count_alert_threshold"]))
            )
            st.session_state["pixels_per_meter"] = float(
                a3.number_input(
                    "Px / Meter (0=off)",
                    0.0,
                    500.0,
                    float(st.session_state["pixels_per_meter"]),
                    5.0,
                    help="Set >0 to enable estimated km/h & m/s speed from camera calibration.",
                )
            )

        st.divider()
        st.markdown("**Polygon Detection Zones**")
        zc1, zc2, zc3, zc4 = st.columns([2, 1, 1, 1])
        z_name = zc1.text_input("New Zone Name", value=f"Zone {len(st.session_state['zones']) + 1}", key="new_z_name")
        z_preset = zc2.selectbox("Shape Preset", ["Left Half", "Right Half", "Center Box", "Bottom Strip"], key="new_z_preset")
        z_restricted = zc3.checkbox("Restricted Area", value=False, key="new_z_rest")
        if zc4.button("Add Zone", key="add_zone_btn"):
            presets = {
                "Left Half": [(0.05, 0.08), (0.48, 0.08), (0.48, 0.92), (0.05, 0.92)],
                "Right Half": [(0.52, 0.08), (0.95, 0.08), (0.95, 0.92), (0.52, 0.92)],
                "Center Box": [(0.25, 0.20), (0.75, 0.20), (0.75, 0.80), (0.25, 0.80)],
                "Bottom Strip": [(0.05, 0.65), (0.95, 0.65), (0.95, 0.95), (0.05, 0.95)],
            }
            st.session_state["zones"].append(
                {"name": z_name, "points": presets[z_preset], "restricted": z_restricted}
            )
            st.rerun()

        if st.session_state["zones"]:
            for i, z in enumerate(st.session_state["zones"]):
                r1, r2 = st.columns([5, 1])
                tag = "RESTRICTED" if z.get("restricted") else "MONITORED"
                r1.caption(f"• **{z['name']}** [{tag}] — {len(z['points'])} vertices")
                if r2.button("Remove", key=f"rm_zone_{i}"):
                    st.session_state["zones"].pop(i)
                    st.rerun()


def persist_session(
    kind: str,
    source: str,
    pipe: VisionPipeline,
    output_path: Path | None,
    status: str,
) -> int | None:
    """Export CSV + JSON artifacts and save session + events to PostgreSQL/SQLAlchemy."""
    if pipe.frames <= 0:
        return None
    uid = uuid.uuid4().hex[:8]
    summary = pipe.summary()
    csv_p = export_detections_csv(pipe.analytics.detection_rows, DATA_DIR / "exports" / f"{kind}_{uid}.csv")
    json_p = export_session_json(
        summary=summary,
        events=pipe.analytics.events,
        density_history=pipe.analytics.density_history,
        metadata={
            "kind": kind,
            "source": source,
            "model": pipe.model_name,
            "tracker_type": pipe.tracker_cfg.normalized_type(),
            "conf": pipe.conf,
            "iou": pipe.iou,
            "imgsz": pipe.imgsz,
        },
        path=DATA_DIR / "exports" / f"{kind}_{uid}.json",
    )
    st.session_state["latest_analytics"] = {
        "source": source,
        "model": pipe.model_name,
        "tracker_type": pipe.tracker_cfg.normalized_type(),
        "summary": summary,
        "events": list(pipe.analytics.events),
        "density_history": list(pipe.analytics.density_history),
        "heatmap_bgr": pipe.analytics.render_heatmap_image(),
        "csv_path": str(csv_p),
        "json_path": str(json_p),
    }
    try:
        return db.save(
            events=pipe.analytics.events,
            kind=kind,
            source=source,
            model=pipe.model_name,
            tracker_type=pipe.tracker_cfg.normalized_type(),
            conf=pipe.conf,
            iou=pipe.iou,
            imgsz=pipe.imgsz,
            status=status,
            output_path=str(output_path.resolve()) if output_path and output_path.exists() else None,
            csv_path=str(csv_p.resolve()),
            json_path=str(json_p.resolve()),
            summary=summary,
            analytics_config=pipe.analytics.cfg.to_dict(),
            density_history=pipe.analytics.density_history,
        )
    except Exception as exc:
        print(f"DB save skipped: {exc}")
        return None
