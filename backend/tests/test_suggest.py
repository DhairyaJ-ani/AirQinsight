"""The buttons with the next questions, and the one answer that must have none."""

import asyncio

from app.agent import suggest
from app.agent.graph import run_agent


def test_the_buttons_stay_with_the_place_and_day():
    buttons = suggest.after({"location": "Worli", "observation_date": "2025-11-23", "intent": "analysis", "audience": "officer", "last_query": "NO₂ in Worli"})
    assert buttons[0] == {"label": "Case file: Worli", "query": "Build a case for Worli on 2025-11-23"} and len(buttons) == 3


def test_someone_who_fainted_is_not_told_to_sit_up():
    result = asyncio.run(run_agent("gas leak smell, my mother fainted", "faint"))
    response = result["response"]
    assert suggest.after(result) == []
    assert "108" in response and "fresh air" in response and "do not sit them up" in response
