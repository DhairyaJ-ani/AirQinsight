"""The chatbot portal: maps in the chat, places without a map, and the ready-made questions."""

import re
from pathlib import Path

import pytest

from app.agent.graph import run_agent
from app.agent.parser import parse_intent
from app.agent.validators import validate_fields

PRESETS = re.findall(r"query: '([^']+)'", (Path(__file__).parents[2] / "frontend/app/chatbot/_components/SuggestedPrompts.tsx").read_text())


@pytest.mark.asyncio
@pytest.mark.parametrize("question", PRESETS)
async def test_no_ready_made_question_asks_back(question):
    asked = validate_fields(await parse_intent({"user_query": question, "history": []}))
    assert asked["intent"] != "general_question" and not asked["missing_fields"], asked.get("response")
    assert asked["intent"] == "knowledge" or asked["location"] in ("Mumbai", "Andheri")


@pytest.mark.asyncio
async def test_the_map_of_a_neighbourhood_is_a_map():
    out = await run_agent("Show me the NO2 map of Chembur", "map-3")
    art = next(a for a in out["artifacts"] if a["type"] == "map")
    assert "lat=19.0365" in art["data"]["image_url"] and "You named no day" in out["response"]


def test_there_are_eight_ready_made_questions():
    assert len(PRESETS) == 8


@pytest.mark.asyncio
async def test_a_stored_day_is_shown_as_a_picture(auth_client):
    out = await run_agent("Show me the NO2 map of Mumbai on 23 Nov 2025", "map-1")
    art = next(a for a in out["artifacts"] if a["type"] == "map")
    assert "Worli 103" in out["response"] and "trust the circles" in out["response"] and out["mission_cards"] == []
    picture = await auth_client.get(art["data"]["image_url"])
    assert picture.status_code == 200 and picture.content[:4] == b"\x89PNG"
    assert (await auth_client.get("/api/v1/evidence/map?date=2024-01-01")).status_code == 404


@pytest.mark.asyncio
async def test_a_place_without_a_map_gets_no_green_verdict():
    out = await run_agent("Show me the NO2 map of Pune on 23 Nov 2025", "map-2")
    assert "No stored map for this place and day" in out["response"] and "LOW" not in out["response"] and out["mission_cards"] == []


@pytest.mark.asyncio
async def test_a_question_about_one_place_is_not_answered_with_the_city_list():
    asked = await parse_intent({"user_query": "What evidence is there for Andheri East?", "history": []})
    assert "**Andheri**" in asked["response"] and "Where to look first" not in asked["response"]


@pytest.mark.asyncio
async def test_where_a_drone_is_needed_searches_the_city_not_the_last_neighbourhood():
    await run_agent("Is a drone needed in Chembur on 2026-11-23?", "drone-city")
    out = (await run_agent("where do we need drone recon find such place and make its report with all stats on the above day", "drone-city"))["response"]
    assert "**Location:** Mumbai" in out and "2026-11-23" in out and "2 place(s)" in out and "Rashtriya Chemicals" in out
    assert "forecast" not in out and "generated=" not in out  # nothing the drone PDF does not hold
    await run_agent("Is a drone needed in Chembur on 2026-11-23?", "drone-here")
    assert "**Location:** Chembur" in (await run_agent("where in this area do we need a drone? make a report", "drone-here"))["response"]


@pytest.mark.parametrize("language", ["en", "hi", "mr"])
def test_the_drone_report_has_figures_for_each_place(language):
    from app.services.reports_service import _drone_mission

    mission = _drone_mission("Mumbai", "72.77,18.88,73.12,19.32", "2026-11-23", language)
    text = "\n".join(mission["lines"])
    assert len(mission["plans"]) == 2 and mission["picture"]
    assert text.count("### ") == 2 and text.count("250 m") == 2 and text.count("−30%") >= 2 and text.count("(limit 80" if language == "en" else "80, WHO 25") == 2
