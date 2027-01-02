"""Chats shared by several copies of the backend."""

import asyncio

from app.agent import graph
from app.agent.memory import MAX_HISTORY, SESSION_TTL_SEC, RedisSessionStore


class FakeRedis(dict):
    def set(self, key, value, ex):
        assert ex == SESSION_TTL_SEC
        self[key] = value


def test_another_copy_answers_the_follow_up(monkeypatch):
    shared = FakeRedis()
    monkeypatch.setattr(graph, "session_store", RedisSessionStore(shared))
    asyncio.run(graph.run_agent("PM2.5 in Worli in November 2026", "s1"))
    monkeypatch.setattr(graph, "session_store", RedisSessionStore(shared))  # the next question lands on another copy
    answer = asyncio.run(graph.run_agent("and in December?", "s1"))["response"]
    assert "Worli" in answer and "PM2.5" in answer
    other = asyncio.run(graph.run_agent("and in December?", "s2"))["response"]
    assert "Worli" not in other  # a chat never sees another one


def test_the_history_stays_short():
    store = RedisSessionStore(FakeRedis())
    for i in range(MAX_HISTORY + 5):
        store.add_message("s", "user", str(i))
    history = store.get("s")["history"]
    assert len(history) == MAX_HISTORY and history[-1]["content"] == str(MAX_HISTORY + 4)
