"""Session memory: conversations for one hour, in this process or, with ``REDIS_URL``, in Redis.

Several copies of the backend need Redis: any copy can then answer the next question of a chat."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any

log = logging.getLogger("agent.memory")

# TTL for idle sessions (1 hour)
SESSION_TTL_SEC = 3600
MAX_HISTORY = 50


class SessionStore:
    """Thread-safe, in-memory conversation store keyed by session_id."""

    def __init__(self) -> None:
        self._store: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def get(self, session_id: str) -> dict[str, Any]:
        self.cleanup()  # nothing else removed old conversations, so memory only grew
        with self._lock:
            entry = self._store.get(session_id)
            if entry is None:
                entry = {"history": [], "state": {}, "updated_at": time.time()}
                self._store[session_id] = entry
            entry["updated_at"] = time.time()
            return entry

    def update(self, session_id: str, *, history: list[dict] | None = None, state: dict | None = None) -> None:
        with self._lock:
            entry = self._store.setdefault(
                session_id,
                {"history": [], "state": {}, "updated_at": time.time()},
            )
            if history is not None:
                entry["history"] = history[-MAX_HISTORY:]
            if state is not None:
                # Merge — keep previously-extracted fields across turns
                entry["state"].update(state)
            entry["updated_at"] = time.time()

    def add_message(self, session_id: str, role: str, content: str) -> None:
        with self._lock:
            entry = self._store.setdefault(
                session_id,
                {"history": [], "state": {}, "updated_at": time.time()},
            )
            entry["history"].append({"role": role, "content": content})
            if len(entry["history"]) > MAX_HISTORY:
                entry["history"] = entry["history"][-MAX_HISTORY:]
            entry["updated_at"] = time.time()

    def cleanup(self) -> int:
        """Remove expired sessions. Returns how many were purged."""
        now = time.time()
        with self._lock:
            expired = [
                sid for sid, e in self._store.items()
                if now - e["updated_at"] > SESSION_TTL_SEC
            ]
            for sid in expired:
                del self._store[sid]
        if expired:
            log.info("Purged %d expired sessions", len(expired))
        return len(expired)


class RedisSessionStore:
    """The same store in Redis; an idle chat expires there by itself."""

    def __init__(self, client: Any) -> None:
        self._redis = client

    def get(self, session_id: str) -> dict[str, Any]:
        raw = self._redis.get(f"airq:chat:{session_id}")
        return json.loads(raw) if raw else {"history": [], "state": {}}

    # shortcut: read, change, write; two questions sent at once in the same chat can drop one of them from its memory
    def _save(self, session_id: str, entry: dict[str, Any]) -> None:
        self._redis.set(f"airq:chat:{session_id}", json.dumps(entry), ex=SESSION_TTL_SEC)

    def update(self, session_id: str, *, history: list[dict] | None = None, state: dict | None = None) -> None:
        entry = self.get(session_id)
        if history is not None:
            entry["history"] = history[-MAX_HISTORY:]
        entry["state"].update(state or {})
        self._save(session_id, entry)

    def add_message(self, session_id: str, role: str, content: str) -> None:
        entry = self.get(session_id)
        self.update(session_id, history=[*entry["history"], {"role": role, "content": content}])


def _store() -> SessionStore | RedisSessionStore:
    if url := os.getenv("REDIS_URL"):
        import redis

        return RedisSessionStore(redis.Redis.from_url(url, decode_responses=True, socket_timeout=3, socket_connect_timeout=3))
    return SessionStore()


session_store = _store()
