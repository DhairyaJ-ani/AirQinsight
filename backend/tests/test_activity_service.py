"""Calls to the account database go over the internet; other users must not wait for them, and they must still decide who gets in."""

import asyncio
import threading
import time
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from app import dependencies
from app.services import admin_service, auth_service
from app.services.activity_service import log_activity

PROFILE = {"id": "u", "email": "a@example.com", "role": "ADMIN", "is_blocked": False}


def database(data=None, seconds: float = 0.0) -> MagicMock:
    client = MagicMock()
    query = client.table.return_value
    for step in ("select", "insert", "update", "eq", "single"):
        getattr(query, step).return_value = query

    def answer(*_, **__):
        time.sleep(seconds)
        return MagicMock(data=data)

    query.execute.side_effect = answer
    client.storage.from_.return_value.upload.side_effect = answer

    def sign_in(*_):
        time.sleep(seconds)
        return MagicMock(user=MagicMock(id="u"), session=MagicMock(access_token="t"))

    client.auth.sign_in_with_password.side_effect = sign_in
    return client


def upload(client):
    file = MagicMock(filename="a.csv", content_type="text/csv")

    async def read():
        return b"x"

    file.read = read
    return admin_service.upload_dataset(client, "u", file, "poi")


@pytest.mark.parametrize("call, data", [
    (lambda c: log_activity(c, "u", "LOGIN"), None),
    (lambda c: auth_service.login(c, "a@example.com", "x"), PROFILE),
    (admin_service.list_users, [PROFILE]),
    (lambda c: admin_service.block_user(c, "u", "other", True), PROFILE),
    (upload, None),
], ids=["log", "login", "list users", "block user", "upload"])
def test_a_slow_database_does_not_hold_up_others(call, data):
    async def longest_wait() -> float:
        task, longest = asyncio.create_task(call(database(data, 0.3))), 0.0
        while not task.done():
            start = time.perf_counter()
            await asyncio.sleep(0.01)
            longest = max(longest, time.perf_counter() - start)
        await task
        return longest

    assert asyncio.run(longest_wait()) < 0.2


def test_the_demo_user_has_no_account_to_log_to():
    client = MagicMock()
    asyncio.run(log_activity(client, dependencies.DEMO_USER["id"], "EXPORT_REPORT"))
    client.table.assert_not_called()


@pytest.mark.parametrize("profile, refused", [(PROFILE, None), ({**PROFILE, "is_blocked": True}, 403), (None, 401)])
def test_only_a_known_user_who_is_not_blocked_gets_in(profile, refused, monkeypatch):
    monkeypatch.setattr(dependencies, "decode_supabase_jwt", lambda _: {"sub": "u"})
    monkeypatch.setattr(dependencies, "get_supabase", lambda: database(profile))
    check = dependencies.get_current_user(MagicMock(), "token")
    if refused is None:
        assert asyncio.run(check) == profile
        return
    with pytest.raises(HTTPException) as error:
        asyncio.run(check)
    assert error.value.status_code == refused


def test_first_questions_at_once_load_the_language_model_once(monkeypatch):
    from functools import lru_cache

    from app.agent import rewrite, understanding

    loads = []

    @lru_cache(maxsize=2)
    def load(name="model"):
        loads.append(name)
        time.sleep(0.1)

    monkeypatch.setattr(understanding, "_model", load)
    rewrite._english.cache_clear()
    threads = [threading.Thread(target=rewrite.spelling, args=("trafic",)) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rewrite._english.cache_clear()
    assert len(loads) == 1
