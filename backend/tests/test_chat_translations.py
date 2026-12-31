"""Hindi and Marathi answers: no sentence of a whole answer may stay in English."""

import re

import pytest

from app.agent.mission_controller import mission_controller
from app.agent.specialists import analysis_agent, compliance_agent, drone_agent, forecast_agent
from app.agent.translations import LINES, translate

SEVERE = {
    "current": {"mean": 95.0, "pct_vs_naaqs": 19},
    "hotspots": [{"rank": 1, "near": "Sion", "value": 130.0, "band": "unhealthy", "sources": ["traffic", "power_plant"]}],
    "anomalies": [{"kinds": ["exceedance", "spike", "local_source"], "near": "Sion", "value": 130.0, "baseline": 60.0, "area_km2": 4.2,
                   "reasons": ["traffic", "power_plant", "dense_urban", "unlisted", "stagnant", "low_mixing"]}],
    "population": {"above_naaqs": 1200},
    "forecast": {"wind_speed": 11.2, "wind_from_deg": 290, "horizons": [{"hours": 1, "mean": 95.0}, {"hours": 6, "mean": 120.0}],
                 "alerts": [{"code": c, "hours": 6, "share": 0.4, "place": "Sion", "level": "warning"}
                            for c in ("persisting", "exceedance_expected", "improving", "localized_peak", "no_exceedance")]},
    "haze": {"latest": {"class": "severe"}},
    "flight_plans": [{"airspace": {"zone": "red"}, "battery": {"remaining_pct": 5}}],
}


async def _answer(language, data):
    state = {"language": language, "location": "Mumbai", "intent": "analysis", "requested_tasks": ["analysis"],
             "tool_results": {"analysis": {"status": "success", "data": data}}}
    for step in (analysis_agent, forecast_agent, compliance_agent, drone_agent, mission_controller):
        state = await step(state)
    return state


def _english(text):
    return [line for line in text.split("\n") if re.search("[A-Za-z]{4}", line) and not re.search("[\u0900-\u097F]", line)]


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["hi", "mr"])
async def test_severe_answer_is_fully_translated(language):
    state = await _answer(language, SEVERE)
    cards = state["mission_cards"]
    texts = [state["response"], *(c.get(k) or "" for c in cards for k in ("headline", "summary")),
             *(a for c in cards for a in c.get("recommended_actions", []))]
    assert not [line for t in texts for line in _english(t)]
    assert "Likely" not in state["response"] and "exceeds" not in state["response"]
    compliance = next(c for c in cards if c["type"] == "compliance")
    assert compliance["cpcb_status"] == "EXCEEDED"  # codes stay: the page picks the colour by them


@pytest.mark.asyncio
async def test_english_answer_is_untouched():
    response = (await _answer("en", SEVERE))["response"]
    assert "This is 19% above the CPCB 24-h limit." in response and not re.search("[\u0900-\u097F]", response)


def test_numbers_and_placeholders_survive():
    for english, hindi, marathi in LINES:
        names = sorted(re.findall(r"\{\w\}", english))
        assert names == sorted(re.findall(r"\{\w\}", hindi)) == sorted(re.findall(r"\{\w\}", marathi)), english
    assert "31.4 µg/m³" in translate("Area mean NO2 is **31.4 µg/m³** (NORMAL).", "hi")


def test_place_names_and_unknown_lines_stay():
    assert translate("Something new the code says", "hi") == "Something new the code says"
    assert "Navi Mumbai" in translate("**Location:** Navi Mumbai", "mr")


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["en", "hi", "mr"])
async def test_no_drone_where_a_station_can_check(language):
    checks = [{"near": "Sion", "station": "Kurla", "km": 1.2, "model": 130.0, "reading": 90.0}]
    state = await _answer(language, {**SEVERE, "flight_plans": [], "station_checks": checks})
    assert state["drone_result"]["deploy"] is False
    assert "Kurla" in state["response"] and "90 µg/m³" in state["response"]
    if language != "en":
        assert not _english(state["response"])


@pytest.mark.parametrize("language", ["hi", "mr"])
def test_station_forecast_lines_leave_no_english(language):
    for line in ("PM2.5 forecast (XGBoost + LightGBM on CPCB readings), average of 17 CPCB stations in Mumbai:",
                 "• 30 Dec 21:00: 71 µg/m³ (latest reading, 12 h old)"):
        out = translate(line, language)
        assert not any(word in out for word in ("forecast", "average", "stations", "latest", "old")), out


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["en", "hi", "mr"])
@pytest.mark.parametrize("wind", [(3.0, 270.0), None])
async def test_live_question_gets_a_checked_drone_target(monkeypatch, language, wind):
    from app.services import flight_service

    monkeypatch.setattr(flight_service, "wind_now", lambda *_: wind)
    day = {"stations": [{"name": "Sion"}] * 3, "city": "Mumbai", "whole_city": True, "nearest_km": 1.0}
    out = (await drone_agent({"station_day": day, "bbox": "72.77,18.88,73.12,19.32"}))["drone_result"]
    assert out["airspace_ok"] is not None and (out["weather_ok"] is None) == (wind is None) and out["deploy"] is False
    if language != "en":
        assert not _english(translate(out["decision_reason"], language))
