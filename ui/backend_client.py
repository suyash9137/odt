"""Resilient frontend client for backend health checks with bounded retries and friendly UI states."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

import streamlit as st

from backend_config import BackendConfig, get_backend_config


@dataclass
class BackendHealthResult:
    ok: bool
    status_code: int | None
    latency_ms: float
    attempts: int
    message: str
    error: str | None = None
    payload: dict[str, Any] | None = None


def check_backend_health(cfg: BackendConfig | None = None) -> BackendHealthResult:
    """Ping the configured backend /health endpoint with bounded exponential backoff."""
    cfg = cfg or get_backend_config()
    target = cfg.health_url
    if not target:
        return BackendHealthResult(
            ok=True,
            status_code=200,
            latency_ms=0.0,
            attempts=0,
            message="Running in local standalone mode (BACKEND_URL not set).",
        )

    delay = cfg.backoff_base_sec
    last_err: str | None = None
    last_code: int | None = None
    t0_all = time.perf_counter()

    for attempt in range(1, cfg.max_retries + 1):
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(target, method="GET", headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=cfg.timeout_sec) as resp:
                code = int(resp.getcode())
                raw = resp.read().decode("utf-8", errors="replace")
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                if code == 200:
                    try:
                        data = json.loads(raw) if raw.strip().startswith("{") else None
                    except json.JSONDecodeError:
                        data = None
                    return BackendHealthResult(
                        ok=True,
                        status_code=200,
                        latency_ms=latency_ms,
                        attempts=attempt,
                        message=f"Backend healthy ({latency_ms} ms).",
                        payload=data,
                    )
                last_code = code
                last_err = f"Unexpected HTTP {code}"
        except urllib.error.HTTPError as exc:
            last_code = int(exc.code)
            last_err = f"HTTP {exc.code}"
        except Exception as exc:
            last_err = str(exc)

        if attempt < cfg.max_retries:
            time.sleep(min(delay, 8.0))
            delay *= 2.0

    total_ms = round((time.perf_counter() - t0_all) * 1000, 1)
    return BackendHealthResult(
        ok=False,
        status_code=last_code,
        latency_ms=total_ms,
        attempts=cfg.max_retries,
        message="Backend is temporarily unavailable (it may be waking up from inactivity). Please retry shortly.",
        error=last_err,
    )


def render_backend_status_panel() -> None:
    """Display resilient backend status in the UI without infinite retry loops."""
    cfg = get_backend_config()
    if not cfg.health_url:
        return

    c1, c2 = st.columns([4, 1])
    if c2.button("Check Backend", key="btn_check_backend"):
        with st.spinner("Checking remote backend availability..."):
            st.session_state["backend_health_result"] = check_backend_health(cfg)
    elif "backend_health_result" not in st.session_state:
        with st.spinner("Connecting to backend..."):
            st.session_state["backend_health_result"] = check_backend_health(cfg)

    res: BackendHealthResult = st.session_state["backend_health_result"]
    if res.ok:
        c1.success(f"{res.message} (`{cfg.health_url}`)")
    else:
        c1.warning(f"{res.message} (Attempts: {res.attempts}, Last error: {res.error})")
