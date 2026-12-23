"""Session history, analytics events, model configs, and zone presets in PostgreSQL + SQLAlchemy."""
import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, List, Optional

from dotenv import load_dotenv
from sqlalchemy import JSON, ForeignKey, create_engine, func, or_, select, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

load_dotenv()

_BACKEND_META: dict[str, Any] = {
    "dialect": "postgresql",
    "is_postgres": True,
    "fallback_reason": None,
}


def _normalize_db_url(raw_url: str) -> str:
    """Normalize Render/standard postgres:// or postgresql:// URLs for psycopg3 + SQLAlchemy."""
    url = raw_url.strip()
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


class Base(DeclarativeBase):
    pass


class Run(Base):
    """Persisted detection/tracking session."""

    __tablename__ = "detection_sessions"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    kind: Mapped[str]
    source: Mapped[str]
    model: Mapped[str]
    tracker_type: Mapped[str] = mapped_column(default="bytetrack")
    conf: Mapped[float]
    iou: Mapped[float]
    imgsz: Mapped[int] = mapped_column(default=480)
    status: Mapped[str]
    output_path: Mapped[str | None] = mapped_column(default=None)
    csv_path: Mapped[str | None] = mapped_column(default=None)
    json_path: Mapped[str | None] = mapped_column(default=None)
    summary: Mapped[dict] = mapped_column(JSON, default=dict)
    analytics_config: Mapped[dict] = mapped_column(JSON, default=dict)
    density_history: Mapped[list] = mapped_column(JSON, default=list)

    events: Mapped[list["AnalyticsEvent"]] = relationship(
        back_populates="session", cascade="all, delete-orphan", lazy="selectin"
    )


class AnalyticsEvent(Base):
    """Timestamped event or alert recorded during a session."""

    __tablename__ = "analytics_events"

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("detection_sessions.id", ondelete="CASCADE"), index=True)
    timestamp_sec: Mapped[float]
    frame_idx: Mapped[int]
    event_type: Mapped[str]
    severity: Mapped[str] = mapped_column(default="info")
    label: Mapped[str | None] = mapped_column(default=None)
    track_id: Mapped[int | None] = mapped_column(default=None)
    zone_name: Mapped[str | None] = mapped_column(default=None)
    message: Mapped[str]
    details: Mapped[dict] = mapped_column(JSON, default=dict)

    session: Mapped[Run] = relationship(back_populates="events")


class ModelConfig(Base):
    """Saved model & tracker configuration + optional benchmark results."""

    __tablename__ = "model_configs"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    name: Mapped[str]
    model_path: Mapped[str]
    task: Mapped[str] = mapped_column(default="detect")
    conf: Mapped[float] = mapped_column(default=0.35)
    iou: Mapped[float] = mapped_column(default=0.50)
    imgsz: Mapped[int] = mapped_column(default=480)
    tracker_type: Mapped[str] = mapped_column(default="bytetrack")
    track_buffer: Mapped[int] = mapped_column(default=60)
    match_thresh: Mapped[float] = mapped_column(default=0.80)
    notes: Mapped[str] = mapped_column(default="")
    benchmark_json: Mapped[dict] = mapped_column(JSON, default=dict)


class ZonePreset(Base):
    """Reusable virtual line, polygon zone, and camera calibration preset."""

    __tablename__ = "zone_presets"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    name: Mapped[str]
    config_json: Mapped[dict] = mapped_column(JSON, default=dict)


@lru_cache
def engine():
    raw_url = os.getenv("DATABASE_URL", "").strip()
    allow_fallback = os.getenv("VISION_ALLOW_SQLITE_FALLBACK", "1") == "1"

    if not raw_url:
        if not allow_fallback:
            raise RuntimeError("DATABASE_URL environment variable is required in production.")
        data_dir = Path(os.getenv("DATA_DIR", "data"))
        data_dir.mkdir(parents=True, exist_ok=True)
        sqlite_path = data_dir / "vision_local.db"
        e = create_engine(f"sqlite:///{sqlite_path}", pool_pre_ping=True)
        Base.metadata.create_all(e)
        _BACKEND_META.update(
            {
                "dialect": "sqlite",
                "is_postgres": False,
                "fallback_reason": "DATABASE_URL not set; using local SQLite fallback.",
            }
        )
        return e

    url = _normalize_db_url(raw_url)
    if url.startswith("sqlite"):
        e = create_engine(url, pool_pre_ping=True)
        Base.metadata.create_all(e)
        _BACKEND_META.update({"dialect": "sqlite", "is_postgres": False, "fallback_reason": None})
        return e

    try:
        e = create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 5})
        with e.connect() as conn:
            conn.execute(text("SELECT 1"))
        Base.metadata.create_all(e)
        _BACKEND_META.update({"dialect": "postgresql", "is_postgres": True, "fallback_reason": None})
        return e
    except Exception as exc:
        if not allow_fallback:
            raise RuntimeError(f"PostgreSQL connection failed ({type(exc).__name__}).") from exc
        data_dir = Path(os.getenv("DATA_DIR", "data"))
        data_dir.mkdir(parents=True, exist_ok=True)
        sqlite_path = data_dir / "vision_local.db"
        e = create_engine(f"sqlite:///{sqlite_path}", pool_pre_ping=True)
        Base.metadata.create_all(e)
        _BACKEND_META.update(
            {
                "dialect": "sqlite",
                "is_postgres": False,
                "fallback_reason": f"PostgreSQL unreachable ({type(exc).__name__}); using local SQLite fallback.",
            }
        )
        return e


def backend_info() -> dict[str, Any]:
    """Return active database backend details."""
    engine()
    return dict(_BACKEND_META)


def save(events: list[dict[str, Any]] | None = None, **fields: Any) -> int:
    """Persist a detection session and optional timestamped events."""
    with Session(engine()) as s:
        run = Run(**fields)
        s.add(run)
        s.flush()
        if events:
            for ev in events:
                s.add(
                    AnalyticsEvent(
                        session_id=run.id,
                        timestamp_sec=float(ev.get("timestamp_sec", 0.0)),
                        frame_idx=int(ev.get("frame_idx", 0)),
                        event_type=str(ev.get("event_type", "event")),
                        severity=str(ev.get("severity", "info")),
                        label=ev.get("label"),
                        track_id=ev.get("track_id"),
                        zone_name=ev.get("zone_name"),
                        message=str(ev.get("message", "")),
                        details=ev.get("details") or {},
                    )
                )
        s.commit()
        return run.id


def history(
    limit: int = 100,
    kind: str | None = None,
    status: str | None = None,
    model: str | None = None,
    search: str | None = None,
) -> list[Run]:
    """Query saved sessions with optional filtering and search."""
    with Session(engine()) as s:
        stmt = select(Run)
        if kind and kind != "All":
            stmt = stmt.where(Run.kind == kind)
        if status and status != "All":
            stmt = stmt.where(Run.status == status)
        if model and model != "All":
            stmt = stmt.where(Run.model == model)
        if search:
            pat = f"%{search.strip()}%"
            stmt = stmt.where(or_(Run.source.ilike(pat), Run.model.ilike(pat), Run.tracker_type.ilike(pat)))
        stmt = stmt.order_by(Run.id.desc()).limit(limit)
        return list(s.scalars(stmt))


def get_session(run_id: int) -> Run | None:
    with Session(engine()) as s:
        return s.get(Run, run_id)


def delete(run_id: int) -> None:
    with Session(engine()) as s:
        obj = s.get(Run, run_id)
        if obj is not None:
            s.delete(obj)
            s.commit()


def save_model_config(**fields: Any) -> int:
    with Session(engine()) as s:
        cfg = ModelConfig(**fields)
        s.add(cfg)
        s.commit()
        return cfg.id


def list_model_configs(limit: int = 50) -> list[ModelConfig]:
    with Session(engine()) as s:
        return list(s.scalars(select(ModelConfig).order_by(ModelConfig.id.desc()).limit(limit)))


def delete_model_config(cfg_id: int) -> None:
    with Session(engine()) as s:
        obj = s.get(ModelConfig, cfg_id)
        if obj is not None:
            s.delete(obj)
            s.commit()


def save_zone_preset(name: str, config_json: dict[str, Any]) -> int:
    with Session(engine()) as s:
        preset = ZonePreset(name=name, config_json=config_json)
        s.add(preset)
        s.commit()
        return preset.id


def list_zone_presets(limit: int = 50) -> list[ZonePreset]:
    with Session(engine()) as s:
        return list(s.scalars(select(ZonePreset).order_by(ZonePreset.id.desc()).limit(limit)))


def delete_zone_preset(preset_id: int) -> None:
    with Session(engine()) as s:
        obj = s.get(ZonePreset, preset_id)
        if obj is not None:
            s.delete(obj)
            s.commit()
