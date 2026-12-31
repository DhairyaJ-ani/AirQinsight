"""Questions about drones on a past day, and the check of the sites listed at a pinned point."""

import re

import numpy as np
import pytest

from app.agent.graph import run_agent
from app.agent.parser import asks_for_drone, parse_intent
from app.agent.translations import translate
from app.services import flight_service, site_evidence, upload_data
from ml_engine.simulator.scenarios import SECTOR_SHARES

MUMBAI = (72.77, 18.88, 73.12, 19.32)
AIRPORT = (72.845, 19.08, 72.87, 19.10)
ASKED = "on 23 nov 2025 find where drone rec is needed make a report for that"
DHARAVI = {"id": "d", "name": "Dharavi", "lat": 19.041, "lon": 72.853}
MAHUL = {"id": "m", "name": "Mahul", "lat": 19.018, "lon": 72.895}


@pytest.mark.asyncio
async def test_the_question_gets_the_drone_answer_not_the_general_report():
    general = await run_agent("make a report for mumbai on 23 nov 2025", "drone-q")
    asked = await run_agent(ASKED, "drone-q")  # the city comes from the turn before
    assert asked["response"] != general["response"]
    assert asked["drone_result"]["status"] == "recommended" and len(asked["drone_result"]["flight_plans"]) == 2
    planned = [p["target"]["near"] for p in asked["drone_result"]["flight_plans"]]
    assert planned == ["Mumbai Refinery", "Aditya Birla Science and Technology Company"]
    assert "only the Central Government can allow drones: ANAM GARMENTS" in asked["response"]
    assert "close to a restricted site (Bhabha" in asked["response"]
    assert all((p["relocation"] or p)["decision"] == "conditional" for p in asked["drone_result"]["flight_plans"])
    assert [c["type"] for c in asked["mission_cards"]] == ["drone", "report"]
    assert next(a for a in asked["artifacts"])["focus"] == "drone"
    after = await run_agent("make a report for mumbai on 23 nov 2025", "drone-q")
    assert after["response"] == general["response"] and "focus" not in after["artifacts"][0]


@pytest.mark.asyncio
async def test_drone_words_without_report_and_other_words():
    state = await parse_intent({"user_query": "where was a drone needed in Mumbai on 23 nov 2025"})
    assert state["intent"] == "analysis" and state["drone_asked"]
    assert asks_for_drone("23 नवंबर को ड्रोन कहाँ चाहिए") and not asks_for_drone("Request Form Submission: drone")
    assert not (await parse_intent({**state, "user_query": "report for Mumbai on 23 nov 2025"}))["drone_asked"]


def test_targets_are_dirty_that_day_unmeasured_apart_and_never_a_restricted_site():
    for date in ("2025-11-21", "2025-11-23", "2026-11-10"):
        values, *_ = upload_data.read_day(date)
        found = flight_service.day_targets(date, MUMBAI)
        assert found["targets"] and any("Atomic" in s for s in found["no_fly"])
        assert found["red"] and all(flight_service.in_red_zone(t) for t in found["red"])
        for t in found["targets"]:
            assert not flight_service.in_red_zone(t)
            assert t["km"] > flight_service.VERIFY_KM and t["value"] > np.median(values) and t["above"] / t["days"] >= site_evidence.USUALLY
            assert not flight_service.NO_FLY.search(t["near"])
            flight = flight_service.plan(t, 1.0, 0.0)
            launch = (flight["relocation"] or flight)["home"]
            for place in t["avoid"]:  # at most the short launch distance nearer to a restricted site
                km = [site_evidence._apart(*place, *p)[0] for p in ((launch["lat"], launch["lon"]), (t["lat"], t["lon"]))]
                assert km[0] > km[1] - 0.51


def test_a_flight_goes_to_the_named_site_not_to_the_cells_centre():
    target = next(t for t in flight_service.day_targets("2026-12-20", MUMBAI)["targets"] if t["near"] == "Trombay Thermal Power Station")
    assert (target["lat"], target["lon"]) == pytest.approx((19.0006, 72.8995), abs=1e-3)  # the plant, on land
    assert target["beside"] and target["km"] > flight_service.VERIFY_KM


def test_small_area_other_city_and_unknown_day():
    assert not flight_service.day_mission("2025-11-23", (72.825, 19.015, 72.850, 19.038), "Dadar")["plans"]
    for date, area in (("2024-01-01", MUMBAI), ("2025-11-23", (76.84, 28.40, 77.35, 28.88))):
        with pytest.raises(LookupError):
            flight_service.day_targets(date, area)


@pytest.mark.asyncio
async def test_a_place_beside_the_airport_gets_no_flight():
    from app.services.case_service import _drone

    mission = flight_service.day_mission("2026-11-23", AIRPORT, "Vile Parle")
    assert not mission["plans"] and mission["closed"] and "no drone flight can be suggested" in mission["lines"][0]
    lines, plans = _drone("Vile Parle", 19.09, 72.8575, AIRPORT, "2026-11-23", "en")
    assert not plans and "Central Government" in " ".join(lines) and "No flight needed" not in " ".join(lines)


@pytest.mark.parametrize("language", ["hi", "mr"])
def test_every_line_is_translated(language):
    lines = [line for day, area in (("2025-11-23", MUMBAI), ("2025-11-23", (72.825, 19.015, 72.850, 19.038)), ("2026-11-23", AIRPORT))
             for line in flight_service.day_mission(day, area, "Mumbai")["lines"]]
    for line in lines:
        assert re.search("[\u0900-\u097F]", translate(line, language)), line
        assert not re.search(r"\b(the|away|left|days)\b", translate(line, language)), translate(line, language)


@pytest.mark.asyncio
async def test_the_drone_pdf_is_about_the_flights(auth_client):
    import io

    import pdfplumber

    asked = await run_agent("where was a drone needed in Mumbai on 23 nov 2025, make a report", "drone-pdf")
    body = {"region_name": "Mumbai", "city": "Mumbai", "bbox": asked["artifacts"][0]["bbox"], "end_date": "2025-11-23", "use_ai": False, "focus": "drone"}
    for language in ("en", "hi"):
        response = await auth_client.post("/api/v1/reports/generate", json={**body, "language": language})
        assert response.status_code == 200, response.text
        with pdfplumber.open(io.BytesIO(response.content)) as pdf:
            text = "\n".join(p.extract_text() for p in pdf.pages)
        assert "Mumbai Refinery" in text and "Aditya Birla" in text
        for place in flight_service.day_mission("2025-11-23", tuple(map(float, body["bbox"].split(","))), "Mumbai")["targets"]:
            assert place["near"] in " ".join(text.split()) and place["near"] in asked["response"]
        assert language != "en" or ("Drone Survey Report" in text and "Weather-adjusted" not in text)


def _wind_world(monkeypatch, towards):
    """Two years in which a cell is dirtier with north wind, but only in the years ``towards`` says so."""
    rng = np.random.default_rng(0)
    dates = [str(d) for d in np.arange("2024-12-21", "2026-12-21", dtype="datetime64[D]")]
    north = np.arange(len(dates)) % 3 == 0
    stack = rng.normal(100, 3, (len(dates), 13, 10))
    for half, dirty in enumerate(towards):
        days = north & ((np.arange(len(dates)) >= len(dates) // 2) == bool(half))
        stack[days, 9, 1] *= 1.4 if dirty else 1
    monkeypatch.setattr(site_evidence, "_history", lambda: (dates, stack, np.where(north, 0.0, -3.0), np.where(north, -3.0, 0.0)))
    site_evidence._relative.cache_clear()
    site_evidence.pattern.cache_clear()


@pytest.fixture(autouse=True)
def _fresh():
    yield
    site_evidence._relative.cache_clear()
    site_evidence.pattern.cache_clear()


def test_a_sign_must_show_in_both_years(monkeypatch):
    ask = lambda: site_evidence.contributions(18.977, 72.836, "2025-11-21", [DHARAVI])["sites"][0]  # noqa: E731
    _wind_world(monkeypatch, (True, True))
    assert ask()["result"] == "possible" and 30 <= ask()["percent"] <= 50
    _wind_world(monkeypatch, (True, False))
    assert ask()["label"] == "Not confirmed"
    _wind_world(monkeypatch, (False, False))
    assert ask()["label"] == "No clear sign"


@pytest.mark.asyncio
async def test_contributions_say_how_much_and_what_they_are_not(auth_client):
    body = {"lat": 18.977, "lon": 72.836, "date": "2025-11-21", "sites": [DHARAVI, MAHUL]}
    out = (await auth_client.post("/api/v1/analyze/contributions", json=body)).json()
    by_id = {s["id"]: s for s in out["sites"]}
    assert by_id["d"]["percent"] >= 10 and by_id["d"]["result"] in ("supports", "possible")
    assert by_id["m"]["percent"] is None and by_id["m"]["label"] == "Rarely upwind"
    moved = sum(d["ugm3"] for d in out["cell"]["drivers"])  # the parts add up to the 250 m value on the map
    assert len(out["cell"]["drivers"]) == 5 and abs(out["cell"]["average"] + moved - out["cell"]["value"]) < 0.4
    assert "Not shares" in out["limits"] and "almost no wind" in out["day"]
    near = (await auth_client.post("/api/v1/analyze/contributions", json={**body, "lat": 19.04, "lon": 72.85})).json()
    assert next(s for s in near["sites"] if s["id"] == "d")["label"] == "Too close to tell"
    assert (await auth_client.post("/api/v1/analyze/contributions", json={**body, "lat": 28.6, "lon": 77.2})).status_code == 404


def test_a_sign_of_one_year_mostly_returns_in_the_next():
    first = np.arange(len(site_evidence._history()[0])) < 365
    kept = []
    for row in range(13):
        for col in range(10):
            for bearing in range(0, 360, 45):
                a, b = (site_evidence.wind_effect(row, col, bearing, days) for days in (first, ~first))
                if a["sure"] and abs(a["percent"]) >= 10 and b["percent"] is not None:
                    kept.append(a["percent"] * b["percent"] > 0)
    assert len(kept) > 200 and np.mean(kept) >= 0.9


@pytest.mark.asyncio
@pytest.mark.parametrize("question", ["how much does traffic contribute to NO2 in Mumbai", "what are the sources of pollution in mumbai",
                                      "मुंबई के प्रदूषण में वाहनों का योगदान कितना है", "मुंबईच्या प्रदूषणाचे स्रोत काय आहेत",
                                      "मुंबई में प्रदूषण में यातायात का हिस्सा कितना है", "मुंबईच्या प्रदूषणात वाहतुकीचा वाटा किती आहे"])
async def test_the_chat_gives_the_published_shares(question):
    answer = (await run_agent(question, f"shares-{hash(question)}"))["response"]
    for sector in ("traffic", "power_plant"):
        assert f"{SECTOR_SHARES[sector]:.1%}" in answer
    assert "NEERI" in answer and "3.9%" in answer and "5,800 kg" in answer and abs(sum(SECTOR_SHARES.values()) - 1) < 1e-9


def test_every_text_shows_the_simulators_shares():
    from pathlib import Path

    from app.agent import translations
    from ml_engine.simulator import impact

    page = Path(__file__).parents[2] / "frontend/app/simulator/page.tsx"
    for path in (impact.__file__, translations.__file__, page):
        text = Path(path).read_text(encoding="utf-8")
        assert all(f"{share:.1%}" in text for share in SECTOR_SHARES.values()), path
        assert not any(old in text for old in ("28.2%", "16.8%", "34.8%", "20.2%")), path


@pytest.mark.asyncio
async def test_no_mumbai_shares_for_other_cities_gases_or_days():
    for question in ("how much does traffic contribute to NO2 in Delhi", "sources of pollution from pm2.5 in Mumbai",
                     "sources of pollution in Mumbai on 21 nov 2025", "what are the data sources and licences"):
        assert "27.1%" not in ((await parse_intent({"user_query": question})).get("response") or ""), question


@pytest.mark.asyncio
@pytest.mark.parametrize("language,question,title", [
    ("en", "make a report on the sources of pollution in Mumbai on 23 nov 2025", "Pollution Sources Report"),
    ("hi", "मुंबई में 23 नवंबर 2025 के प्रदूषण के स्रोत की रिपोर्ट बनाओ", "NEERI"),
])
async def test_a_sources_report_holds_shares_and_250_m_hotspots(auth_client, language, question, title):
    import io

    import pdfplumber

    asked = await run_agent(question, f"sources-{language}")
    [report] = asked["artifacts"]
    assert report["focus"] == "sources" and "27.1%" in asked["response"] and "SHAP" in asked["response"]
    assert [c["type"] for c in asked["mission_cards"]] == ["report"]
    body = {"region_name": "Mumbai", "city": "Mumbai", "bbox": report["bbox"], "end_date": "2025-11-23", "language": language, "focus": "sources"}
    response = await auth_client.post("/api/v1/reports/generate", json=body)
    with pdfplumber.open(io.BytesIO(response.content)) as pdf:
        text = "\n".join(p.extract_text() for p in pdf.pages)
    assert title in text and "27.1%" in text and "**" not in text and "ₓ" not in text


@pytest.mark.asyncio
async def test_mumbai_shares_are_not_offered_for_another_city():
    from app.agent.parser import parse_intent

    asked = await parse_intent({"user_query": "make a report on the sources of pollution in Delhi on 23 nov 2025", "conversation_history": []})
    assert asked["intent"] == "report" and not asked["sources_asked"]
