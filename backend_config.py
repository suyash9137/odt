"""Central backend URL and availability-monitoring configuration (no hardcoded secrets)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class BackendConfig:
    """Centralized configuration for backend URL, health path, timeouts, and retries."""

    backend_url: str
    health_path: str
    timeout_sec: float
    max_retries: int
    backoff_base_sec: float
    health_port: int

    @property
    def health_url(self) -> str:
        if not self.backend_url:
            return ""
        base = self.backend_url.rstrip("/")
        path = self.health_path if self.health_path.startswith("/") else f"/{self.health_path}"
        return f"{base}{path}"


def get_backend_config() -> BackendConfig:
    return BackendConfig(
        backend_url=os.getenv("BACKEND_URL", "").strip(),
        health_path=os.getenv("BACKEND_HEALTH_PATH", "/health").strip() or "/health",
        timeout_sec=max(1.0, float(os.getenv("REQUEST_TIMEOUT_SEC", "8"))),
        max_retries=max(1, min(5, int(os.getenv("REQUEST_MAX_RETRIES", "3")))),
        backoff_base_sec=max(0.2, float(os.getenv("REQUEST_BACKOFF_SEC", "1.0"))),
        health_port=int(os.getenv("HEALTH_PORT", os.getenv("PORT", "8080"))),
    )
