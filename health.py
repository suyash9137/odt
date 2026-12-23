"""Lightweight /health endpoint (stdlib only, no AI models, no DB queries, no secrets)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def health_payload() -> dict[str, Any]:
    """Return minimal, non-sensitive health status."""
    return {
        "status": "ok",
        "service": "sightline-vision",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


class HealthHandler(BaseHTTPRequestHandler):
    """Minimal HTTP handler responding 200 OK on /health."""

    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] in {"/health", "/healthz"}:
            body = json.dumps(health_payload()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        return  # keep logs quiet during frequent health checks


def create_health_server(host: str = "0.0.0.0", port: int = 8080) -> ThreadingHTTPServer:
    """Create a standalone lightweight /health HTTP server."""
    return ThreadingHTTPServer((host, port), HealthHandler)


def register_fastapi_health(app: Any) -> None:
    """Optional helper to attach GET /health to an existing FastAPI/Starlette app."""
    @app.get("/health")
    def _health() -> dict[str, Any]:
        return health_payload()


if __name__ == "__main__":
    from backend_config import get_backend_config

    cfg = get_backend_config()
    srv = create_health_server(port=cfg.health_port)
    print(f"Health endpoint listening on http://0.0.0.0:{cfg.health_port}/health")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.server_close()
