"""All 6 workspace screens for the Sightline AI Vision Intelligence Platform."""
from __future__ import annotations

import json
import re
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import db
from engine import (
    DATA_DIR,
    DATASET_DIR,
    MODEL_DIR,
    MODEL_MANAGER,
    benchmark_model,
    detect_hardware,
    export_analytics_report,
    export_detections_csv,
    export_session_json,
    frames as frame_iter,
    get_model_classes,
    inspect_dataset,
    list_available_models,
    open_source,
    process_images_batch,
    process_video,
    train_custom_model,
    Writer,
)
from .backend_client import render_backend_status_panel
from .components import build_pipeline, get_session_manager, persist_session, zone_and_line_editor
from .theme import page_banner, render_event_list, render_hud


def _safe_filename(name: str) -> str:
    """Strip directory components and unsafe characters from uploaded filenames."""
    base = Path(name).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", base) or f"upload_{uuid.uuid4().hex[:6]}"


def _dark_layout(fig: go.Figure, height: int = 280) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,33,0.7)",
        margin=dict(l=20, r=20, t=36, b=24),
        height=height,
        font=dict(family="Archivo, sans-serif", color="#d8e2ec"),
    )
    return fig


def screen_command_center() -> None:
    hw = detect_hardware()
    db_info = db.backend_info()
    badge = "POSTGRESQL CONNECTED" if db_info["is_postgres"] else "LOCAL SQLITE FALLBACK"
    tone = "ok" if db_info["is_postgres"] else "warn"
    page_banner("Command Center", "System telemetry, active pipelines, and recent intelligence events.", badge, tone)

    try:
        runs = db.history(limit=200)
    except Exception as exc:
        st.error(f"Database error: {exc}")
        runs = []

    mgr = get_session_manager()
    active_jobs = [s for s in mgr.list_sessions() if s.status in {"queued", "running", "paused"}]
    total_objects = sum(int((r.summary or {}).get("total", 0)) for r in runs)
    total_alerts = sum(int((r.summary or {}).get("alerts_count", 0)) for r in runs)

    render_hud(
        [
            ("Compute Device", hw["device"].upper(), "cyan"),
            ("RAM Available", f"{hw['ram_available_gb']} / {hw['ram_total_gb']} GB", ""),
            ("CPU Cores", hw["cpu_cores"], ""),
            ("Loaded Models", len(MODEL_MANAGER.loaded_keys()), "green"),
            ("Saved Sessions", len(runs), ""),
            ("Active Jobs", len(active_jobs), "warn" if active_jobs else ""),
            ("Tracked Objects", total_objects, "cyan"),
            ("Total Alerts", total_alerts, "red" if total_alerts else "green"),
        ]
    )

    if not db_info["is_postgres"] and db_info.get("fallback_reason"):
        st.info(
            f"Database status: {db_info['fallback_reason']}. Configure `DATABASE_URL` in `.env` and run `setup.sql` for PostgreSQL."
        )

    render_backend_status_panel()

    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.subheader("Active & Recent Background Jobs")
        jobs = mgr.list_sessions()
        if not jobs:
            st.caption("No background video jobs submitted in this session. Submit jobs from **Video Intelligence**.")
        else:
            for job in jobs[:6]:
                st.markdown(
                    f"**{job.name}** (`{job.session_id}`) — `{job.status.upper()}` • {job.frames_done} frames ({job.progress:.0%})"
                )
                st.progress(min(1.0, float(job.progress)))

        st.subheader("Recent Sessions")
        if runs:
            df = pd.DataFrame(
                [
                    {
                        "ID": r.id,
                        "Kind": r.kind,
                        "Source": r.source,
                        "Model": r.model,
                        "Tracker": getattr(r, "tracker_type", "bytetrack"),
                        "Objects": (r.summary or {}).get("total", 0),
                        "Avg ms": (r.summary or {}).get("avg_ms", 0),
                        "Status": r.status,
                    }
                    for r in runs[:10]
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.caption("No completed sessions yet.")

    with c2:
        st.subheader("Recent Intelligence Events")
        recent_events: list[dict[str, Any]] = []
        if st.session_state.get("latest_analytics"):
            recent_events = st.session_state["latest_analytics"].get("events", [])
        elif runs and runs[0].events:
            recent_events = [
                {
                    "timestamp_sec": e.timestamp_sec,
                    "frame_idx": e.frame_idx,
                    "event_type": e.event_type,
                    "severity": e.severity,
                    "message": e.message,
                }
                for e in runs[0].events
            ]
        render_event_list(recent_events, limit=12)


def screen_live_vision() -> None:
    page_banner("Live Vision", "Real-time webcam and RTSP/network stream monitoring with spatial alerts.", "LIVE STREAM", "cyan")
    zone_and_line_editor()

    c1, c2, c3 = st.columns([1.2, 2, 1])
    src_mode = c1.radio("Input Source", ["Local Webcam", "RTSP / Network Stream"], horizontal=True)
    if src_mode == "Local Webcam":
        source: int | str = int(c2.number_input("Camera Index", 0, 8, 0))
        src_label = f"camera_{source}"
    else:
        source = c2.text_input("Stream URL", placeholder="rtsp://user:pass@192.168.1.50:554/stream1")
        src_label = source or "rtsp_stream"
    keep_rec = c3.checkbox("Record annotated MP4", help="Privacy-first: nothing is recorded unless explicitly enabled.")

    run_live = st.toggle("Start Live Vision", value=False)
    if not run_live:
        st.info("Local-only processing. Enable **Start Live Vision** to connect to your camera or RTSP stream.")
        return

    if isinstance(source, str) and not source.strip():
        st.warning("Enter a valid RTSP or HTTP video stream URL.")
        return

    try:
        with st.spinner("Initializing model & stream..."):
            pipe = build_pipeline(fps_hint=15.0)
            cap, first = open_source(source)
    except Exception as exc:
        st.error(str(exc))
        return

    out_path = DATA_DIR / "outputs" / f"live_{uuid.uuid4().hex[:8]}.mp4" if keep_rec else None
    writer = None
    writer_frames = 0
    status = "complete"
    col_vid, col_alerts = st.columns([2.2, 1])
    view = col_vid.empty()
    hud_box = col_vid.empty()
    alert_box = col_alerts.empty()

    try:
        writer = Writer(out_path, first, 10.0) if out_path else None
        t_start = time.perf_counter()
        for frame in frame_iter(cap, first):
            img, stats = pipe.process(frame, timestamp_sec=time.perf_counter() - t_start)
            if writer:
                target_n = max(1, round((time.perf_counter() - t_start) * 10) - writer_frames)
                for _ in range(target_n):
                    writer.write(img)
                    writer_frames += 1
            view.image(img, channels="BGR", use_container_width=True)
            with hud_box.container():
                render_hud(
                    [
                        ("In Frame", stats.get("total_now", 0), "cyan"),
                        ("Unique", stats.get("total", 0), ""),
                        ("FPS", f"{stats.get('fps', 0):.1f}", "green"),
                        ("Latency", f"{stats.get('infer_ms', 0):.0f} ms", ""),
                        ("Density", stats.get("density_level", "Low"), "warn" if stats.get("density_level") == "High" else ""),
                        ("Alerts", stats.get("alerts_count", 0), "red" if stats.get("alerts_count") else ""),
                    ]
                )
            with alert_box.container():
                st.markdown("**Live Events & Alerts**")
                render_event_list(pipe.analytics.events, limit=8)
        st.warning("Stream ended.")
    except Exception as exc:
        status = "error"
        st.error(f"Stream stopped: {exc}")
    finally:
        cap.release()
        if writer:
            writer.close()
        persist_session("webcam" if isinstance(source, int) else "rtsp", src_label, pipe, out_path, status)


def screen_video_intelligence() -> None:
    page_banner("Video Intelligence", "Process uploaded videos, multiple concurrent sessions, or single/batch images.", "MULTI-INPUT ENGINE", "info")
    zone_and_line_editor()

    tab_vid, tab_img, tab_batch, tab_queue = st.tabs(
        ["Video Analysis & Seek", "Single Image Detection", "Batch Images & Videos", "Background Queue"]
    )

    with tab_vid:
        up = st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv", "webm"], key="vid_up")
        use_sample = st.checkbox("Use bundled sample clip (samples/sample.mp4)", value=(up is None), disabled=up is not None)
        col_a, col_b = st.columns(2)
        run_sync = col_a.button("Process Video (Interactive)", type="primary", disabled=not (up or use_sample))
        run_bg = col_b.button("Queue Background Job", disabled=not (up or use_sample))

        if run_sync or run_bg:
            uid = uuid.uuid4().hex[:8]
            name = up.name if up else "sample.mp4"
            if up:
                src = DATA_DIR / "uploads" / f"{uid}{Path(up.name).suffix.lower()}"
                src.write_bytes(up.getbuffer())
            else:
                src = Path("samples/sample.mp4")
            dst = DATA_DIR / "outputs" / f"video_{uid}.mp4"

            if run_bg:
                cfg_snap = dict(st.session_state)
                mgr = get_session_manager()

                def _factory():
                    return build_pipeline()

                def _done(sess):
                    try:
                        csv_p = export_detections_csv(sess.detection_rows, DATA_DIR / "exports" / f"bg_{sess.session_id}.csv")
                        json_p = export_session_json(
                            sess.summary,
                            sess.events,
                            sess.density_history,
                            {"source": sess.name, "model": sess.model, "tracker_type": sess.tracker_type},
                            DATA_DIR / "exports" / f"bg_{sess.session_id}.json",
                        )
                        db.save(
                            events=sess.events,
                            kind="video",
                            source=sess.name,
                            model=sess.model,
                            tracker_type=sess.tracker_type,
                            conf=float(cfg_snap["conf"]),
                            iou=float(cfg_snap["iou"]),
                            imgsz=int(cfg_snap["imgsz"]),
                            status=sess.status,
                            output_path=str(Path(sess.dst_path).resolve()),
                            csv_path=str(csv_p.resolve()),
                            json_path=str(json_p.resolve()),
                            summary=sess.summary,
                            density_history=sess.density_history,
                        )
                    except Exception as exc:
                        print(f"Background DB save error: {exc}")

                job = mgr.submit_video(name, src, dst, _factory, on_complete=_done)
                st.success(f"Queued background job `{job.session_id}` for **{name}**. Track it in the **Background Queue** tab.")
            else:
                try:
                    pipe = build_pipeline()
                except Exception as exc:
                    st.error(str(exc))
                    return
                bar = st.progress(0.0)
                view, hud_slot = st.empty(), st.empty()

                def _on_frame(img, stats, frac):
                    bar.progress(frac, text=f"Frame {stats['frames']} • {stats['infer_ms']:.0f} ms")
                    if stats["frames"] % 3 == 1:
                        view.image(img, channels="BGR", use_container_width=True)
                        with hud_slot.container():
                            render_hud(
                                [
                                    ("Unique Objects", stats["total"], "cyan"),
                                    ("In Frame", stats.get("total_now", 0), ""),
                                    ("FPS", f"{stats['fps']:.1f}", "green"),
                                    ("Latency", f"{stats['infer_ms']:.0f} ms", ""),
                                    ("Alerts", stats.get("alerts_count", 0), "red" if stats.get("alerts_count") else ""),
                                ]
                            )

                status = "interrupted"
                try:
                    process_video(src, dst, pipe, on_frame=_on_frame)
                    status = "complete"
                except Exception as exc:
                    status = "error"
                    st.error(f"Processing failed: {exc}")
                finally:
                    sid = persist_session("video", name, pipe, dst if dst.exists() else None, status)
                if status == "complete":
                    bar.empty()
                    view.empty()
                    hud_slot.empty()
                    st.session_state["last_video_result"] = {
                        "path": str(dst),
                        "source": name,
                        "session_id": sid,
                        "summary": pipe.summary(),
                        "events": list(pipe.analytics.events),
                    }

        res = st.session_state.get("last_video_result")
        if res and Path(res["path"]).exists():
            st.success(f"Completed **{res['source']}** (Session #{res.get('session_id', 'local')})")
            st.video(res["path"])

            # Frame-by-frame Seek & Inspect
            cap = cv2.VideoCapture(res["path"])
            total_f = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1)
            if total_f > 1:
                seek_f = st.slider("Frame Inspector (Seek)", 0, total_f - 1, 0, key="seek_slider")
                cap.set(cv2.CAP_PROP_POS_FRAMES, seek_f)
                ok, sframe = cap.read()
                if ok and sframe is not None:
                    st.image(sframe, channels="BGR", caption=f"Frame {seek_f} / {total_f - 1}")
            cap.release()

            # Exports
            latest = st.session_state.get("latest_analytics") or {}
            e1, e2, e3, e4 = st.columns(4)
            e1.download_button("Download MP4", Path(res["path"]).read_bytes(), Path(res["path"]).name, "video/mp4")
            if latest.get("csv_path") and Path(latest["csv_path"]).exists():
                e2.download_button("Download CSV", Path(latest["csv_path"]).read_bytes(), Path(latest["csv_path"]).name, "text/csv")
            if latest.get("json_path") and Path(latest["json_path"]).exists():
                e3.download_button("Download JSON", Path(latest["json_path"]).read_bytes(), Path(latest["json_path"]).name, "application/json")
            rep_path = export_analytics_report(
                res["summary"], res["events"], {"source": res["source"], "model": st.session_state["model_name"]}, DATA_DIR / "exports" / "latest_report.md"
            )
            e4.download_button("Download Report (.md)", rep_path.read_bytes(), "vision_report.md", "text/markdown")

    with tab_img:
        img_up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp", "bmp"], key="single_img")
        if img_up and st.button("Run Image Detection", type="primary"):
            tmp_p = DATA_DIR / "uploads" / f"img_{uuid.uuid4().hex[:8]}{Path(img_up.name).suffix}"
            tmp_p.write_bytes(img_up.getbuffer())
            bgr = cv2.imread(str(tmp_p))
            if bgr is None:
                st.error("Could not decode uploaded image.")
            else:
                pipe = build_pipeline()
                out_img, stats = pipe.process_image(bgr)
                c_l, c_r = st.columns([2, 1])
                c_l.image(out_img, channels="BGR", use_container_width=True)
                with c_r:
                    render_hud([("Detections", stats["total"], "cyan"), ("Latency", f"{stats['infer_ms']:.1f} ms", "green")])
                    if stats.get("classification_top"):
                        st.dataframe(pd.DataFrame(stats["classification_top"], columns=["Class", "Confidence"]), hide_index=True)
                    elif stats["detections"]:
                        st.dataframe(pd.DataFrame(stats["detections"])[["label", "conf", "bbox"]], hide_index=True)
                    st.download_button(
                        "Download JSON",
                        json.dumps(stats, indent=2),
                        file_name=f"{Path(img_up.name).stem}_detections.json",
                        mime="application/json",
                    )

    with tab_batch:
        batch_imgs = st.file_uploader(
            "Batch Images", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True, key="batch_imgs"
        )
        if batch_imgs and st.button("Process Image Batch", type="primary"):
            batch_dir = DATA_DIR / "uploads" / f"batch_{uuid.uuid4().hex[:6]}"
            batch_dir.mkdir(parents=True, exist_ok=True)
            saved_paths = []
            for f in batch_imgs:
                p = batch_dir / _safe_filename(f.name)
                p.write_bytes(f.getbuffer())
                saved_paths.append(p)
            pipe = build_pipeline()
            out_dir = DATA_DIR / "outputs" / f"batch_{uuid.uuid4().hex[:6]}"
            res_list = process_images_batch(saved_paths, out_dir, pipe)
            st.dataframe(pd.DataFrame([{k: v for k, v in r.items() if k != "detections"} for r in res_list]), hide_index=True)
            for r in res_list[:6]:
                if r.get("output_path") and Path(r["output_path"]).exists():
                    st.image(r["output_path"], caption=f"{r['source']} ({r.get('total', 0)} detections)")

    with tab_queue:
        mgr = get_session_manager()
        jobs = mgr.list_sessions()
        if st.button("Refresh Queue"):
            st.rerun()
        if not jobs:
            st.info("No background jobs yet.")
        for job in jobs:
            with st.container(border=True):
                jc1, jc2, jc3, jc4 = st.columns([2.5, 1, 1, 1])
                jc1.markdown(f"**{job.name}** (`{job.session_id}`) — `{job.status.upper()}` ({job.frames_done} frames)")
                jc1.progress(min(1.0, float(job.progress)))
                if job.status == "running" and jc2.button("Pause", key=f"p_{job.session_id}"):
                    job.control.pause()
                    st.rerun()
                if job.status == "paused" and jc2.button("Resume", key=f"r_{job.session_id}"):
                    job.control.resume()
                    st.rerun()
                if job.status in {"running", "paused", "queued"} and jc3.button("Stop", key=f"s_{job.session_id}"):
                    job.control.stop()
                    st.rerun()
                if job.latest_frame_rgb is not None:
                    jc4.image(job.latest_frame_rgb, caption="Latest frame")
                if job.error:
                    st.error(job.error)


def screen_analytics() -> None:
    page_banner("Analytics", "Class distributions, trajectories, zone dwell times, speed, density & heatmaps.", "INTELLIGENCE", "cyan")
    data = st.session_state.get("latest_analytics")

    try:
        runs = db.history(limit=50)
    except Exception:
        runs = []

    options = []
    if data:
        options.append(("Latest Active Session", data))
    for r in runs:
        options.append((f"#{r.id} — {r.source} ({r.kind}, {r.status})", r))

    if not options:
        st.info("Process a video or live stream first to inspect analytics.")
        return

    choice_idx = st.selectbox("Select Session", range(len(options)), format_func=lambda i: options[i][0])
    chosen = options[choice_idx][1]

    if isinstance(chosen, dict):
        summary = chosen["summary"]
        events = chosen["events"]
        density = chosen["density_history"]
        heatmap_bgr = chosen.get("heatmap_bgr")
    else:
        summary = chosen.summary or {}
        events = [
            {
                "timestamp_sec": e.timestamp_sec,
                "frame_idx": e.frame_idx,
                "event_type": e.event_type,
                "severity": e.severity,
                "label": e.label,
                "track_id": e.track_id,
                "zone_name": e.zone_name,
                "message": e.message,
            }
            for e in (chosen.events or [])
        ]
        density = getattr(chosen, "density_history", []) or []
        heatmap_bgr = None

    render_hud(
        [
            ("Unique Objects", summary.get("total", 0), "cyan"),
            ("Frames", summary.get("frames", 0), ""),
            ("Throughput", f"{summary.get('fps', 0)} FPS", "green"),
            ("Avg Latency", f"{summary.get('avg_ms', 0)} ms", ""),
            ("Events", summary.get("events_count", len(events)), ""),
            ("Alerts", summary.get("alerts_count", 0), "red" if summary.get("alerts_count", 0) else "green"),
        ]
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Class-wise Unique Objects")
        uniq = summary.get("unique", {})
        if uniq:
            fig = px.bar(x=list(uniq.keys()), y=list(uniq.values()), labels={"x": "Class", "y": "Unique IDs"}, color_discrete_sequence=["#ffc23d"])
            st.plotly_chart(_dark_layout(fig), use_container_width=True)
        else:
            st.caption("No confirmed tracks.")

    with c2:
        st.subheader("Movement Direction")
        mov = summary.get("movement", {})
        if mov:
            fig = px.bar(x=list(mov.keys()), y=list(mov.values()), labels={"x": "Direction", "y": "Tracks"}, color_discrete_sequence=["#38bdf8"])
            st.plotly_chart(_dark_layout(fig), use_container_width=True)
        else:
            st.caption("No movement vectors yet.")

    if density:
        st.subheader("Crowd Density & Activity Timeline")
        ddf = pd.DataFrame(density)
        fig = px.area(ddf, x="timestamp_sec", y="count", title="Active Objects Over Time", color_discrete_sequence=["#ffc23d"])
        st.plotly_chart(_dark_layout(fig, height=260), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Zone Occupancy & Dwell Time (Measured)")
        zones = summary.get("zones", {})
        if zones:
            zdf = pd.DataFrame([{"Zone": k, **v} for k, v in zones.items()])
            st.dataframe(zdf, use_container_width=True, hide_index=True)
        else:
            st.caption("No polygon zones were configured for this session.")

    with c4:
        speed_info = summary.get("speed", {})
        mode = speed_info.get("measurement_mode", "pixel_measured")
        label = "Measured px/s & Estimated km/h (Calibrated)" if mode == "calibrated_estimate" else "Measured Pixel Speed & Heading (Uncalibrated)"
        st.subheader(label)
        tracks = speed_info.get("tracks", [])
        if tracks:
            st.dataframe(pd.DataFrame(tracks), use_container_width=True, hide_index=True)
        else:
            st.caption("No track speed records.")

    if heatmap_bgr is not None:
        st.subheader("Spatial Activity Heatmap")
        st.image(heatmap_bgr, channels="BGR", caption="Accumulated object movement & dwell density")

    st.subheader("Event & Alert Timeline")
    render_event_list(events, limit=50)


def screen_model_lab() -> None:
    page_banner("Model Lab", "Select models, benchmark FPS/latency/RAM, import custom weights, inspect datasets & train.", "MODEL LAB", "warn")
    hw = detect_hardware()
    st.caption(
        f"Hardware: **{hw['device'].upper()}** | CPU Cores: **{hw['cpu_cores']}** | "
        f"RAM Available: **{hw['ram_available_gb']} GB** | Recommended `imgsz`: **{hw['recommended_imgsz']}**"
    )

    tab_cat, tab_bench, tab_import, tab_train = st.tabs(
        ["Model Catalog & Configs", "Benchmark & Compare", "Import Custom Weights", "Dataset & Training"]
    )

    with tab_cat:
        models = list_available_models()
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Model": m["key"],
                        "Task": m["task"],
                        "Family": m["family"],
                        "Size (MB)": m["size_mb"],
                        "CPU Tier": m["cpu_tier"],
                        "Cached Locally": m["local_exists"],
                        "Description": m["description"],
                    }
                    for m in models
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Save Active Model Configuration")
        cfg_name = st.text_input("Configuration Name", value=f"{st.session_state['model_name']}_{st.session_state['tracker_type']}")
        cfg_notes = st.text_input("Notes", value="CPU baseline configuration")
        if st.button("Save Config to Database", type="primary"):
            cid = db.save_model_config(
                name=cfg_name,
                model_path=st.session_state["model_name"],
                conf=float(st.session_state["conf"]),
                iou=float(st.session_state["iou"]),
                imgsz=int(st.session_state["imgsz"]),
                tracker_type=st.session_state["tracker_type"],
                track_buffer=int(st.session_state["buffer"]),
                match_thresh=float(st.session_state["match_thresh"]),
                notes=cfg_notes,
            )
            st.success(f"Saved model configuration #{cid}.")

        saved_cfgs = db.list_model_configs()
        if saved_cfgs:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": c.id,
                            "Name": c.name,
                            "Model": c.model_path,
                            "Tracker": c.tracker_type,
                            "Conf": c.conf,
                            "IoU": c.iou,
                            "ImgSz": c.imgsz,
                            "Notes": c.notes,
                        }
                        for c in saved_cfgs
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

    with tab_bench:
        st.markdown("Compare multiple models on the exact same frames (`samples/sample.mp4` or uploaded video).")
        avail = [m["key"] for m in list_available_models()]
        chosen_models = st.multiselect("Models to Benchmark", avail, default=[avail[0]] if avail else [])
        n_frames = st.slider("Frames to Benchmark", 5, 40, 15)
        b_imgsz = st.select_slider("Benchmark Image Size", [320, 480, 640], value=480, key="bench_imgsz")
        if st.button("Run Benchmark", type="primary", disabled=not chosen_models):
            cap, first = open_source("samples/sample.mp4")
            test_frames = []
            for f in frame_iter(cap, first):
                test_frames.append(f)
                if len(test_frames) >= n_frames:
                    break
            cap.release()
            results = []
            prog = st.progress(0.0)
            for idx, mname in enumerate(chosen_models):
                with st.spinner(f"Benchmarking {mname}..."):
                    try:
                        results.append(
                            benchmark_model(
                                mname,
                                test_frames,
                                conf=float(st.session_state["conf"]),
                                iou=float(st.session_state["iou"]),
                                imgsz=int(b_imgsz),
                            )
                        )
                    except Exception as exc:
                        st.error(f"{mname}: {exc}")
                prog.progress((idx + 1) / len(chosen_models))
            st.session_state["benchmark_results"] = results

        if st.session_state.get("benchmark_results"):
            bdf = pd.DataFrame(st.session_state["benchmark_results"])
            st.dataframe(bdf, use_container_width=True, hide_index=True)
            c_b1, c_b2 = st.columns(2)
            c_b1.plotly_chart(_dark_layout(px.bar(bdf, x="model", y="fps", title="Throughput (FPS)", color_discrete_sequence=["#34d399"])), use_container_width=True)
            c_b2.plotly_chart(_dark_layout(px.bar(bdf, x="model", y="mean_ms", title="Mean Inference Latency (ms)", color_discrete_sequence=["#ffc23d"])), use_container_width=True)

    with tab_import:
        w_up = st.file_uploader("Upload Custom YOLO Weights (.pt or .onnx)", type=["pt", "onnx"])
        if w_up and st.button("Import Weights", type="primary"):
            safe_w = _safe_filename(w_up.name)
            dest = MODEL_DIR / safe_w
            dest.write_bytes(w_up.getbuffer())
            try:
                cls_map = get_model_classes(str(dest))
                st.success(f"Imported `{safe_w}` ({len(cls_map)} classes). Now selectable in the sidebar.")
            except Exception as exc:
                st.warning(f"Saved to `{dest}`, but inspection raised: {exc}")

    with tab_train:
        st.markdown("Upload a zipped YOLO dataset (`data.yaml` + `images/` + `labels/`) to inspect or fine-tune.")
        ds_zip = st.file_uploader("Upload Zipped YOLO Dataset (.zip)", type=["zip"])
        if ds_zip:
            safe_zip = _safe_filename(ds_zip.name)
            ds_dir = DATASET_DIR / Path(safe_zip).stem
            ds_dir.mkdir(parents=True, exist_ok=True)
            zip_tmp = DATASET_DIR / safe_zip
            zip_tmp.write_bytes(ds_zip.getbuffer())
            with zipfile.ZipFile(zip_tmp, "r") as zf:
                for member in zf.infolist():
                    target = (ds_dir / member.filename).resolve()
                    if not str(target).startswith(str(ds_dir.resolve())):
                        raise ValueError("Unsafe path in uploaded zip archive.")
                zf.extractall(ds_dir)
            st.session_state["active_dataset_dir"] = str(ds_dir)

        ds_path = st.text_input("Dataset Directory", value=st.session_state.get("active_dataset_dir", ""))
        if ds_path and st.button("Inspect Dataset"):
            try:
                info = inspect_dataset(ds_path)
                st.session_state["dataset_info"] = info
            except Exception as exc:
                st.error(str(exc))

        if st.session_state.get("dataset_info"):
            info = st.session_state["dataset_info"]
            st.json(info)
            t1, t2, t3 = st.columns(3)
            epochs = int(t1.number_input("Epochs", 1, 100, 5))
            batch = int(t2.number_input("Batch Size", 1, 32, 4))
            base_m = t3.selectbox("Base Weights", ["yolo11n.pt", "yolov8n.pt"])
            if st.button("Start Optional Training", type="primary"):
                with st.spinner("Training YOLO model (CPU training may take several minutes)..."):
                    try:
                        res = train_custom_model(info["yaml_path"], base_model=base_m, epochs=epochs, batch=batch)
                        st.success(f"Training complete! Best weights: `{res.get('best_weights')}`")
                        st.json(res)
                    except Exception as exc:
                        st.error(f"Training failed: {exc}")


def screen_history() -> None:
    page_banner("History", "Search, filter, review, export, and manage saved vision sessions.", "PERSISTENCE", "info")
    try:
        all_runs = db.history(limit=200)
    except Exception as exc:
        st.error(f"Database error: {exc}")
        return

    if not all_runs:
        st.info("No saved sessions yet. Run **Live Vision** or **Video Intelligence** to record a session.")
        return

    f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
    q = f1.text_input("Search source / model / tracker", placeholder="sample.mp4, yolo11n...")
    kind_f = f2.selectbox("Type", ["All", "video", "webcam", "rtsp"])
    status_f = f3.selectbox("Status", ["All", "complete", "error", "interrupted", "stopped"])
    models_u = ["All"] + sorted({r.model for r in all_runs})
    model_f = f4.selectbox("Model", models_u)

    runs = db.history(limit=200, kind=kind_f, status=status_f, model=model_f, search=q)
    if not runs:
        st.warning("No sessions match your filters.")
        return

    df = pd.DataFrame(
        [
            {
                "ID": r.id,
                "Created": r.created_at,
                "Type": r.kind,
                "Source": r.source,
                "Model": r.model,
                "Tracker": getattr(r, "tracker_type", "bytetrack"),
                "Status": r.status,
                "Objects": (r.summary or {}).get("total", 0),
                "Frames": (r.summary or {}).get("frames", 0),
                "Avg ms": (r.summary or {}).get("avg_ms", 0),
            }
            for r in runs
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    sel = st.selectbox("Inspect Session", runs, format_func=lambda r: f"#{r.id} • {r.source} ({r.status})")
    s = sel.summary or {}
    render_hud(
        [
            ("Unique Objects", s.get("total", 0), "cyan"),
            ("Frames", s.get("frames", 0), ""),
            ("Avg Latency", f"{s.get('avg_ms', 0)} ms", ""),
            ("Model", sel.model, ""),
            ("Tracker", getattr(sel, "tracker_type", "bytetrack"), ""),
            ("Alerts", s.get("alerts_count", 0), "red" if s.get("alerts_count", 0) else "green"),
        ]
    )

    c_left, c_right = st.columns([1.4, 1])
    with c_left:
        if sel.output_path and Path(sel.output_path).exists():
            st.video(sel.output_path)
        else:
            st.caption("No video file stored for this session.")

        d1, d2, d3, d4 = st.columns(4)
        if sel.output_path and Path(sel.output_path).exists():
            d1.download_button("MP4", Path(sel.output_path).read_bytes(), Path(sel.output_path).name, "video/mp4")
        if getattr(sel, "csv_path", None) and Path(sel.csv_path).exists():
            d2.download_button("CSV", Path(sel.csv_path).read_bytes(), Path(sel.csv_path).name, "text/csv")
        if getattr(sel, "json_path", None) and Path(sel.json_path).exists():
            d3.download_button("JSON", Path(sel.json_path).read_bytes(), Path(sel.json_path).name, "application/json")
        if d4.button("Delete Session", type="secondary"):
            for p_attr in ("output_path", "csv_path", "json_path"):
                p_val = getattr(sel, p_attr, None)
                if p_val:
                    Path(p_val).unlink(missing_ok=True)
            db.delete(sel.id)
            st.rerun()

    with c_right:
        st.subheader("Session Events")
        ev_list = [
            {
                "timestamp_sec": e.timestamp_sec,
                "frame_idx": e.frame_idx,
                "event_type": e.event_type,
                "severity": e.severity,
                "message": e.message,
            }
            for e in (sel.events or [])
        ]
        render_event_list(ev_list, limit=20)
