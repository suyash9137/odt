"""Tests for lightweight /health endpoint, frontend resilience client, and workflow YAML."""
from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

import yaml

from backend_config import BackendConfig
from health import create_health_server
from ui.backend_client import check_backend_health


def test_health_endpoint_returns_200_and_no_secrets() -> None:
    srv = create_health_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
            assert resp.getcode() == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["status"] == "ok"
            assert "timestamp_utc" in data
            raw = json.dumps(data).lower()
            for forbidden in ("password", "database_url", "secret", "c:\\"):
                assert forbidden not in raw

        # Resilient client succeeds
        cfg = BackendConfig(
            backend_url=f"http://127.0.0.1:{port}",
            health_path="/health",
            timeout_sec=2.0,
            max_retries=2,
            backoff_base_sec=0.1,
            health_port=port,
        )
        res = check_backend_health(cfg)
        assert res.ok and res.status_code == 200 and res.attempts == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_frontend_resilience_bounded_retries_on_unreachable_backend() -> None:
    cfg = BackendConfig(
        backend_url="http://127.0.0.1:59999",
        health_path="/health",
        timeout_sec=1.0,
        max_retries=2,
        backoff_base_sec=0.05,
        health_port=59999,
    )
    res = check_backend_health(cfg)
    assert not res.ok
    assert res.attempts == 2
    assert "temporarily unavailable" in res.message.lower()


def test_github_workflow_yaml_valid() -> None:
    wf_path = Path(".github/workflows/render-keepalive.yml")
    assert wf_path.exists()
    data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    # PyYAML parses unquoted `on:` as boolean True
    on_block = data.get("on") if "on" in data else data.get(True)
    assert isinstance(on_block, dict)
    assert "schedule" in on_block and "workflow_dispatch" in on_block
    assert "concurrency" in data
    assert "ping-health" in data.get("jobs", {})
