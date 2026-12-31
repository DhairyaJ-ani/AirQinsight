"""Settings from the environment or ``backend/.env`` (read at call time, so edits apply without a restart)."""

from __future__ import annotations

import os
from contextvars import ContextVar
from pathlib import Path

stored_only: ContextVar[bool] = ContextVar("stored_only", default=False)  # set by the chat's guard while it makes an answer
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def setting(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value:
        return value
    if ENV_FILE.exists():
        from dotenv import dotenv_values

        value = dotenv_values(ENV_FILE).get(name)
    return value or default


def offline() -> bool:
    """``ML_ENGINE_OFFLINE=true``: never call Earth Engine (e.g. during a presentation). Everything is served
    from stored results: pre-computed runs for reports, the last global snapshot for the globe."""
    return stored_only.get() or (setting("ML_ENGINE_OFFLINE", "false") or "").strip().lower() in ("1", "true", "yes", "on")
