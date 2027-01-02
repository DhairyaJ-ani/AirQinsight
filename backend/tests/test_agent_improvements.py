"""Faults found in the assistant's agents: wrong places, tasks that never ran, and unsafe drone clearance."""

import asyncio
from datetime import datetime, timedelta

import pytest

from app.agent import tools
from app.agent.parser import IST, _detect_date, rule_based_parse
from app.agent.specialists import simulator_agent
from app.agent.validators import validate_fields


def test_city_names_are_whole_words_and_the_longest_wins():
    assert rule_based_parse("NO2 forecast for Navi Mumbai")["location"] == "Navi Mumbai"
    assert rule_based_parse("hotspots in Agra")["location"] == "Agra"  # any city with a CPCB station
    assert "location" not in rule_based_parse("Puneet wants a map")


@pytest.mark.parametrize("question,place", [
    ("Worli ka AQI kitna ho gaya", "Worli"),  # "ho gaya" = has become, not the city in Bihar
    ("NO2 near Pali Hill Mumbai on 23 Nov 2025", "Mumbai"),
    ("pollution on Agra Road in Mumbai", "Mumbai"),
    ("pollution kam ho gaya kya", None),
    ("NO2 in Gaya", "Gaya"),
])
def test_our_places_win_over_cities_that_share_a_word(question, place):
    assert (rule_based_parse(question).get("location") or "").split(",")[0] == (place or "")


def test_a_marathi_what_if_is_a_scenario():
    from app.agent.specialists import _WHAT_IF

    assert _WHAT_IF.search("जर वाहतूक बंद केली तर काय होईल")


def test_a_question_with_two_tasks_runs_both():
    parsed = rule_based_parse("Show the hotspots and a forecast for Mumbai")
    assert parsed["intent"] == "multi_task" and parsed["tasks"] == ["forecast", "hotspot"]


def test_each_task_of_a_combined_question_asks_for_what_it_needs():
    state = {"intent": "multi_task", "requested_tasks": ["report", "hotspot"], "user_query": "report and hotspots", "language": "en"}
    assert set(validate_fields(state)["missing_fields"]) == {"bbox", "observation_date", "location"}


def test_hours_in_words_and_today_in_india():
    assert rule_based_parse("forecast for the next five hours")["forecast_hours"] == 5
    assert _detect_date("today") == datetime.now(IST).strftime("%Y-%m-%d")
    assert _detect_date("yesterday") == (datetime.now(IST) - timedelta(days=1)).strftime("%Y-%m-%d")


@pytest.mark.parametrize("box", [None, "", "Mumbai", "1,2,3", "73,19,72,20"])
def test_an_unreadable_area_is_an_error_not_a_park_in_mumbai(box):
    with pytest.raises(ValueError):
        tools._bbox_parts(box)


@pytest.mark.asyncio
async def test_tools_run_side_by_side_and_one_failure_keeps_the_rest(monkeypatch):
    running = asyncio.Event()

    async def waits(state):
        await asyncio.wait_for(running.wait(), 2)  # only finishes when the other tool runs at the same time
        return {"status": "success"}

    async def fails(state):
        running.set()
        raise RuntimeError("no data")

    monkeypatch.setattr(tools, "TOOL_MAP", {"a": waits, "b": fails})
    out = (await tools.execute_tools({"requested_tasks": ["a", "b", "a"]}))["tool_results"]
    assert out["a"]["status"] == "success" and out["b"]["status"] == "error"


@pytest.mark.asyncio
async def test_no_simulation_unless_asked():
    state = {"user_query": "How is the air in Mumbai on 2025-11-05?", "bbox": "72.77,18.88,73.12,19.32", "observation_date": "2025-11-05"}
    assert (await simulator_agent(state))["simulator_result"]["evidence"] == ["simulator_agent: no scenario asked for"]


@pytest.mark.asyncio
async def test_a_day_without_a_map_is_answered_under_the_date_of_the_map_used(monkeypatch):
    from app.agent import tools
    from app.agent.translations import translate

    async def stored(state):
        return {"status": "success", "type": "analysis", "data": {"date": "2026-12-20"}}

    monkeypatch.setitem(tools.TOOL_MAP, "analysis", stored)
    ask = {"requested_tasks": ["analysis"], "location": "Mumbai", "bbox": "72.77,18.88,73.12,19.32"}
    out = await tools.execute_tools({**ask, "observation_date": "2027-01-01"})
    assert (out["observation_date"], out["date_moved"], out["artifacts"][0]["date"]) == ("2026-12-20", True, "2026-12-20")
    assert not (await tools.execute_tools({**ask, "observation_date": "2026-12-20"})).get("date_moved")
    line = "There is no stored map of the day you asked for, so this answer is about the closest day that has one."
    assert all(translate(line, language) != line for language in ("hi", "mr"))
