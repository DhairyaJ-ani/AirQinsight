"""Answers for the people named in the pitch: ward officers, policy makers, health workers, citizens."""

import pytest

from app.agent import indic, understanding
from app.agent.parser import parse_intent
from app.agent.validators import validate_fields

live_now = understanding._now  # before conftest replaces it

# MPCB report, December 2023, Table 3.28: ward -> (vehicle NOx in kg a day, of it heavy diesel)
WARDS = {"S": (4030.2, 2575.2), "R/S": (2699.0, 1734.4), "R/C": (2685.5, 1673.6), "K/W": (2680.2, 1447.3), "L": (2565.3, 1615.9), "K/E": (2529.4, 1349.3)}


async def ask(question):
    return await parse_intent({"user_query": question, "history": []})


@pytest.mark.asyncio
@pytest.mark.parametrize("question,part", [
    ("which ward has the most traffic pollution", "Table 3.28"),
    ("what can the BMC do to reduce NO2", "Table"),
    ("does cutting traffic help more than closing the power plant", "Tables 6.1 and 6.3"),
    ("Can children play outside in Mumbai today?", "children should play inside"),
    ("where should we inspect today in Mumbai", "Where to look first"),
])
async def test_stakeholder_questions_get_their_answer(question, part):
    asked = await ask(question)
    assert asked["intent"] == "knowledge" and part in asked["response"]
    assert "{" not in asked["response"]


@pytest.mark.parametrize("answers", [understanding.ANSWERS, indic.ANSWERS["hi"], indic.ANSWERS["mr"]])
def test_ward_and_measure_numbers_match_the_report(answers):
    for total, diesel in WARDS.values():
        assert f"**{total:,.0f}** ({diesel / total:.0%})" in answers["faq:wards"]
    for before, after in ((245.3, 164.3), (233.2, 156.4), (57.0, 38.1), (43.8, 29.3)):
        assert f"{before:.0f} → **{after:.0f}**" in answers["faq:measures"]


@pytest.mark.asyncio
async def test_two_tasks_in_one_question_both_run():
    asked = await ask("map and report for Mumbai on 23 nov 2025")
    assert asked["requested_tasks"] == ["downscale", "report"]


@pytest.mark.parametrize("language", ["en", "hi", "mr"])
def test_the_last_24_hours_lead_the_health_answer(monkeypatch, language):
    from app.services import station_forecast_service

    day = {"until": "31 Dec 12:00", "mean": 58.4, "stations": [{"name": "Sewri", "mean": 71.2}, {"name": "Powai", "mean": 45.6}]}
    monkeypatch.setattr(station_forecast_service, "last_day", lambda bbox, pollutant: day)
    line = live_now("pm25", 60, language, "Mumbai")
    assert "58" in line and "Sewri (71)" in line and "31 Dec 12:00" in line

    def offline(bbox, pollutant):
        raise LookupError("offline")
    monkeypatch.setattr(station_forecast_service, "last_day", offline)
    assert live_now("pm25", 60, language, "Mumbai") == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("question", [
    "My child cannot breathe, lips are blue, we are in Delhi", "I can't breathe", "I can’t breathe", "My son has asthma and is struggling to breathe now in Delhi",
    "he has chest pain, is the air bad in Mumbai?", "मेरा बच्चा साँस नहीं ले पा रहा है", "सांस लेने में तकलीफ हो रही है", "सीने में दर्द है",
    "माझ्या मुलाला श्वास घेता येत नाही", "श्वास घेण्यास त्रास होतोय", "mera beta saans nahi le pa raha",
])
async def test_an_emergency_gets_108_first_and_nothing_else(question):
    asked = await ask(question)
    first = asked["response"].split("\n")[0]
    assert asked["intent"] == "knowledge" and "108" in first and "µg" not in asked["response"]


@pytest.mark.parametrize("question", ["is the air in Mumbai safe for asthma patients", "NO2 in Mumbai on 23 Nov 2025", "why is my city hard to live in"])
def test_ordinary_questions_are_no_emergency(question):
    from app.agent import emergency

    assert emergency.answer(question) is None


@pytest.mark.asyncio
async def test_health_answers_use_the_city_that_was_named(monkeypatch):
    asked = []
    monkeypatch.setattr(understanding, "_now", lambda pollutant, limit, language, city: asked.append(city) or f"[{city}]")
    answer = (await ask("Is it safe to go for a run in Delhi today?"))["response"]
    assert "[Delhi]" in answer and "Mumbai" not in answer and "PM2.5" in answer
    await ask("I have asthma, can I go outside?")
    assert asked == ["Delhi", ""]  # no city named: no readings of another one


@pytest.mark.asyncio
@pytest.mark.parametrize("question,parts", [
    ("what are the stats for Chembur", ["**Chembur**", "CPCB station Chembur", "Satellite, two years"]),
    ("compare Chembur and Andheri East", ["**Chembur**", "**Andheri**", "Chakala-Andheri East"]),
    ("is Trombay regularly dirtier than its surroundings", ["**Trombay**", "on 362 of 488 clear days", "Usually dirtier"]),
    ("चेंबूर में प्रदूषण कैसा है", ["**Chembur**", "उपग्रह"]),
    ("what is the RMSE and correlation of the map with CPCB stations", ["RMSE", "always answering the average"]),
    ("is the air in Mumbai better than last year", ["2025", "2026", "Do not use the map"]),
    ("how many asthma deaths did NO2 cause in Mumbai", ["I cannot know this"]),
    ("which stations were most often above the limit from 1 Nov to 20 Dec 2026", ["Bandra Kurla Complex", "3 of"]),
    ("NO2 in Mumbai from 1 Nov 2026 to 20 Dec 2026", ["one day at a time"]),
])
async def test_questions_the_reviewers_asked(question, parts):
    asked = await ask(question)
    assert asked["intent"] == "knowledge"
    for part in parts:
        assert part in asked["response"], asked["response"]


@pytest.mark.asyncio
async def test_a_neighbourhood_with_a_date_gets_that_days_analysis():
    asked = await ask("NO2 analysis for Chembur on 23 nov 2025")
    assert asked["intent"] == "analysis" and asked["location"] == "Chembur"


def test_a_sensor_that_hardly_moves_is_not_counted():
    from ml_engine.report import accuracy

    assert not accuracy.pairs()["station"].str.contains("Mahape").any()


@pytest.mark.asyncio
@pytest.mark.parametrize("question,parts", [
    ("Should we ban trucks in Bandra Kurla Complex? How many people would benefit?", ["IITM", "5 of 20", "MPCB", "Tables 6.1 and 6.3"]),
    ("Compare Chembur and Andheri East on 23 Nov 2025", ["measured on 2025-11-23", "**Chembur**", "**Andheri**"]),
    ("Over two years, is Trombay dirtier on the satellite map?", ["362 of 488"]),
    ("How accurate is your map in Mumbai?", ["RMSE"]),
    ("Which communities are most exposed in Mumbai?", ["no data on income"]),
    ("Which Mumbai stations crossed 80 on the most days in November 2025?", ["Where to look first"]),
    ("Is PM2.5 in Mumbai better than last year?", ["PM2.5 in Mumbai stayed about the same", "too few"]),
    ("What was NO2 in Powai?", ["too few for an average"]),
])
async def test_questions_of_the_second_review(question, parts):
    asked = await ask(question)
    assert asked["intent"] == "knowledge"
    for part in parts:
        assert part in asked["response"], asked["response"]


@pytest.mark.asyncio
@pytest.mark.parametrize("question,date,assumed", [
    ("What if we cut traffic by 30% in Mumbai?", "2026-12-20", True),  # the latest clear stored day
    ("What happens in Mumbai on 19 Dec 2026 if we cut industry by 70%?", "2026-12-19", False),
])
async def test_a_what_if_with_a_percentage_is_simulated(question, date, assumed):
    asked = validate_fields(await ask(question))
    assert (asked["intent"], asked["observation_date"], asked["date_assumed"], asked["missing_fields"]) == ("analysis", date, assumed, [])


def test_a_city_without_live_readings_is_said():
    text = understanding.answer_text(live_now("pm25", 60, "en", "Pune"))
    assert "no live readings for Pune" in text


def test_hindi_with_hoti_hai_is_not_marathi():
    assert indic.language("क्या प्रदूषण से सांस की तकलीफ होती है?") == "hi" and indic.language("काल हवा खराब होती") == "mr"


@pytest.mark.asyncio
@pytest.mark.parametrize("question", ["How much does traffic contribute in Delhi?", "What can Delhi do to reduce NO2?", "Which ward in Delhi has the most traffic pollution?",
                                      "Is the air in Delhi better than last year?", "Who are the most exposed people in Delhi?"])
async def test_mumbais_figures_are_never_the_answer_about_another_city(question):
    answer = (await ask(question))["response"]
    assert "**Mumbai only**" in answer and "no such data for Delhi" in answer and "µg/m³" not in answer


@pytest.mark.asyncio
async def test_a_cut_that_can_be_read_two_ways_is_not_simulated():
    out = await ask("What if we increase buses so traffic drops 15% in Mumbai?")
    assert "which cut you mean" in out["response"]


@pytest.mark.asyncio
@pytest.mark.parametrize("question", ["Where can I get air quality data?", "I want to get air quality data for my thesis"])
async def test_someone_who_wants_data_learns_where_it_is(question):
    assert "/api/v1/evidence/csv" in (await ask(question))["response"]
