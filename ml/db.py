"""SQLAlchemy and Flask-Migrate database setup with SQLite/PostgreSQL resolution."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from flask_migrate import Migrate
from flask_sqlalchemy import SQLAlchemy

from ml.config import DEFAULT_HISTORY_DB_PATH

db = SQLAlchemy()
migrate = Migrate()


def resolve_database_uri(explicit_path: Path | str | None = None) -> tuple[str, bool]:
    """Return (sqlalchemy_uri, is_ephemeral).

    Prefers DATABASE_URL (PostgreSQL or custom SQLAlchemy URI). Otherwise uses
    local SQLite under data/, falling back cleanly to /tmp on read-only hosts.
    """
    if explicit_path is not None:
        raw = str(explicit_path)
        if raw.startswith(("sqlite://", "postgresql://", "postgres://")):
            normalized = raw.replace("postgres://", "postgresql://", 1) if raw.startswith("postgres://") else raw
            return normalized, False
        path = Path(raw).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{path.as_posix()}", False

    env_url = os.environ.get("DATABASE_URL", "").strip()
    if env_url:
        if env_url.startswith("postgres://"):
            env_url = env_url.replace("postgres://", "postgresql://", 1)
        return env_url, False

    try:
        DEFAULT_HISTORY_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        probe = DEFAULT_HISTORY_DB_PATH.parent / ".write_probe"
        probe.write_text("", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return f"sqlite:///{DEFAULT_HISTORY_DB_PATH.resolve().as_posix()}", False
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "credilens_v3.db"
        return f"sqlite:///{fallback.resolve().as_posix()}", True
