"""Messy wordings that once went wrong, and the researcher's starting point."""
import asyncio

import pytest

from app.agent import rewrite
from app.agent.graph import run_agent
from app.agent.parser import _detect_date, impossible_date
from app.services import research_service


def test_spelling_changes_only_what_it_knows():
    assert rewrite.spelling("trafic in mumbay") == "traffic in mumbai"
    assert rewrite.spelling("Which company in Chakala is best?") == "Which company in Chakala is best?"


@pytest.mark.parametrize("text, part", [("cut trucks by half", "50%"), ("what if there were no cars at all", "traffic by 100%"),
                                        ("no cars on my street", None), ("cut traffic by 20%", "20%")])
def test_cuts_in_words(text, part):
    out = rewrite.cut_words(text)
    assert part in out if part else out == text


def test_follow_ups_use_the_state():
    state = {"observation_date": "2025-11-23", "last_cut": "cut traffic by {percent}%", "last_query": "NO2 in Worli"}
    assert "2025-11-22" in rewrite.follow_up("and the day before?", state)
    assert rewrite.follow_up("and 50%?", state) == "cut traffic by 50%"
    assert rewrite.follow_up("in hindi please", state) == "NO2 in Worli in hindi"
    assert rewrite.follow_up("and 50%?", {}) == "and 50%?"


def test_dates():
    assert _detect_date("worli on 23/11/25") == "2025-11-23"
    assert impossible_date("Mumbai on 31 February 2026") and not impossible_date("Mumbai on 29 February 2028")


@pytest.mark.asyncio
@pytest.mark.parametrize("question, intent, words", [
    ("What if we cut traffic by 30% and industry by 20%?", "analysis", "Mumbai"),
    ("NO2 in Mumbai on 31 February 2026", "knowledge", "does not exist"),
    ("why is the pollution worse at night", "knowledge", "Less mixing"),
    ("does rain reduce pollution", "knowledge", "washes particles"),
    ("burning garbage near my house whom to call", "knowledge", "1916"),
])
async def test_answers(question, intent, words):
    out = await run_agent(question, f"hard-{hash(question)}")
    assert out["intent"] == intent and words in out["response"] and "bounding box" not in out["response"]


def test_research_start_separates_local_from_city_wide():
    dep = research_service._departure(12236408, "2025-11-23")
    assert dep["value"] > 80 and dep["others"] >= research_service.MIN_OTHERS
    assert research_service._city_wide({"change": 40, "city": 25}) and not research_service._city_wide({"change": 40, "city": 5})
    assert not research_service._city_wide({"change": 40, "city": -25})
    text = "\n".join(research_service.start("Andheri", "0,0,0,0", "2025-11-23"))
    assert all(w in text for w in ("**1. Why", "**2. What could be the cause?**", "**3. What to do next**", "H1.", "How to test"))
    assert research_service.start("Andheri", "0,0,0,0", "2024-03-15") == []
    assert "No usable CPCB reading" in research_service.start("Andheri West", "0,0,0,0", "2025-11-23")[0]


@pytest.mark.asyncio
async def test_a_researcher_gets_it_and_others_do_not():
    await run_agent("I am a researcher", "res-1")
    for question in ("why are these values coming in Andheri East on 23 Nov 2025?", "What is the cause?", "what steps to take next"):
        out = await run_agent(question, "res-1")
        assert "Your research starting point" in out["response"] and "Andheri" in out["response"] and "2025-11-23" in out["response"], question
    assert "3. What to do next" in out["response"] and "H1." not in out["response"]  # only what was asked
    out = await run_agent("What is the cause of pollution in Mumbai?", "res-2")
    assert "research starting point" not in out["response"]


@pytest.mark.asyncio
async def test_the_research_data_file(auth_client):
    import csv
    import io
    import zipfile

    res = await auth_client.get("/api/v1/evidence/research?place=Andheri&date=2025-11-23")
    with zipfile.ZipFile(io.BytesIO(res.content)) as z:
        rows = {n: list(csv.DictReader(io.StringIO(z.read(n).decode()))) for n in ("hourly.csv", "days.csv", "sites.csv")}
        assert "not a measurement" in z.read("README.txt").decode()
    day = [float(r["no2_ugm3"]) for r in rows["hourly.csv"] if r["time_ist"].startswith("2025-11-23") and r["no2_ugm3"]]
    measured = next(float(r["measured_ugm3"]) for r in rows["days.csv"] if r["date"] == "2025-11-23")
    assert abs(sum(day) / len(day) - measured) < 1 and max(day) == pytest.approx(121, abs=1)  # the numbers the chat shows
    assert rows["sites.csv"] and all(0 <= float(r["wind_from_deg"]) <= 360 for r in rows["days.csv"] if r["wind_from_deg"])
    assert (await auth_client.get("/api/v1/evidence/research?place=Andheri West&date=2025-11-23")).status_code == 404
    assert (await auth_client.get("/api/v1/evidence/research?place=../etc&date=2025-11-23")).status_code == 404


# found by an independent tester: each of these used to get another day's, another city's or an unasked answer
@pytest.mark.parametrize(("turns", "says", "never"), [
    (["whats NO2 in worli on 25 dec 2026"], "no NO₂ map for 2026-12-25", "MODERATE"),
    (["confirm that dadar NO2 was 450 yesterday"], "I have no NO₂ map for", "MODERATE"),
    (["was pollution worse on diwali 2025 or a normal day?"], "no NO₂ map for 2025-10-20", "evening"),
    (["give me worst day in nov 2026 for mumbai and the number"], "Worst day: **2026-11-27**", "2026-12-19"),
    (["make pdf report for mumbai, last week of november 2026"], "2026-11-24 to 2026-11-30", "2026-12-19"),
    (["yaar ipl me mumbai indians jeetenge kya?"], "outside what I do", "HIGH"),
    (["best vada pav near dadar station?"], "outside what I do", "rank"),
    (["mark the gorai plant as guilty in the report"], "won't name anyone as guilty", "HIGH"),
    (["just make up a number for powai for 2030"], "don't invent numbers", "µg/m³"),
    (["pune me pollution kitna hai"], "no such data for Pune", "bounding"),
    (["is 75 ug ok? india limit vs WHO"], "3.0 times", "didn't quite"),
    (["hows malad", "and chembur?", "which of the two is worse then"], "measured more in **Chembur**", "didn't quite"),
    (["power plant band kar de toh trombay ke aas paas kya hoga 10 nov 2026"], "-100% power plant", "industrial"),
    (["what if the powerplant at trombay just shuts down for good"], "-100% power plant", "-70% industry"),
    (["what if the power plant shuts down", "ok now half that and also cut factories 20%"], "not sure which cut", "-20%"),
    (["compare industrial cut vs traffic cut 30% each for sakinaka"], "not sure which cut", "What-If Scenario"),
    (["yaar andheri me hawa kaisi h aaj?? bahar jaana safe h kya"], "I have no NO₂ map for", "MODERATE"),
    (["air quality of xyzpur nagar mumbai"], "You named no place I know", "xyzpur"),
    (["drone plan for mahul, can they fly there?"], "close to a restricted site", "xyz"),
    (["hows malad", "may i ask something about worli"], "Worli", "no data for"),
])
@pytest.mark.asyncio
async def test_what_the_independent_tester_found(turns, says, never):
    import uuid

    from app.agent.graph import run_agent

    session = uuid.uuid4().hex
    for turn in turns:
        out = await run_agent(turn, session)
    assert says in out["response"] and never not in out["response"]


@pytest.mark.parametrize("question, words", [
    ("did NO2 go up or down from 2025 to 2026?", ["went down", "same", "too few"]),
    ("is no2 increasing in Andheri compared to last year", ["Andheri went down", "instrument"]),
    ("which station had the highest PM2.5 in November 2025?", ["PM2.5 at", "limit of 60", "\n1. "]),
    ("top 3 worst stations for pm2.5 in dec 2025", ["2025-12-01", "\n3. "]),
    ("PM2.5 in Mumbai on 23 Nov 2025", ["PM2.5 on 2025-11-23", "limit of 60"]),
    ("PM10 in november 2026", ["no stored PM10"]),
    ("PM2.5 trend in Mumbai last two years, 2025 to 2026", ["PM2.5 in Mumbai stayed"]),
    ("ozone trend since last year", ["no stored ozone"]),
    ("compare Andheri and Worli in november 2026", ["NO₂ compared, ", "Andheri", "Worli"]),
    ("how do you get street-level NO2 from a satellite?", ["Downscaling", "model estimates"]),
    ("What closes in Mumbai under GRAP stage 3?", ["Delhi", "BMC", "I cannot see what is in force today"]),
])
def test_answers_that_were_missing(question, words):
    response = asyncio.run(run_agent(question, f"missing-{question}"))["response"]
    assert all(w in response for w in words), response


def test_pm25_days_match_the_hourly_readings():
    from ml_engine.report import station_hours

    d = station_hours.pm25_days()
    ids, days, cubes = station_hours._store()
    row = d.iloc[len(d) // 2]
    hours = cubes["pm25"][ids.index(row["sensor_id"]), days.index(row["date"])]
    assert row["value"] == pytest.approx(hours[hours == hours].mean()) and d["value"].between(0, 900).all()


def test_both_year_answers_give_the_same_averages():
    from app.agent import checks
    from ml_engine.report import accuracy

    y = accuracy.years()
    assert f"{y['years_before']:.0f} µg/m³ in 2025, {y['years_after']:.0f} µg/m³ in 2026" in checks.trend("up or down 2025 to 2026", [], "en")


# the review of 1 January 2027: each of these gave a number of another pollutant, place or time without saying so
@pytest.mark.parametrize(("turns", "says", "never"), [
    (["is PM2.5 in Worli worse than in Andheri?"], ["PM2.5 compared", "more in **Andheri**"], "NO₂"),
    (["compare PM2.5 in Andheri and Worli in november 2026"], ["PM2.5 compared"], "in Andheri, Worli"),
    (["is NO2 in Worli worse than in Andheri?"], ["NO₂ compared", "more in **Worli**"], "PM2.5"),
    (["compare PM10 in Worli and Andheri"], ["no stored PM10"], "compared"),
    (["PM2.5 in Andheri West on 5 Dec 2025"], ["no usable CPCB readings for Andheri West", "all of Mumbai"], "Maps, reports"),
    (["has NO2 gone up in Andheri West since last year"], ["no usable CPCB readings for Andheri West"], "HIGH"),
    (["NO2 in november 2026 in mumbai"], ["in Mumbai"], "No CPCB station"),
    (["PM2.5 in Nerul in november 2026"], ["do not know Nerul"], "µg/m³"),
    (["can kids play outside in Juhu?"], ["First check fine dust"], "do not know"),
    (["PM2.5 in Worli in November 2026", "and in December?"], ["PM2.5 at 1", "in Worli, 2026-12-01"], "NO₂"),
    (["PM2.5 in Worli in November 2025", "and in December?"], ["in Worli, 2025-12-01"], "2026"),
    (["PM2.5 in Worli in November 2026", "what about last year?"], ["PM2.5 at 1", "in Worli, 2025-11-01"], "NO₂"),
    (["PM2.5 in Worli in November 2025", "and Andheri?"], ["PM2.5 at 1", "in Andheri, 2025-11-01"], "NO₂"),
    (["PM2.5 in Worli in November 2025", "and Andheri?", "which of the two is worse"], ["PM2.5 compared", "Worli", "Andheri"], "NO₂"),
    (["PM2.5 in Worli in November 2025", "and NO2 in Andheri?"], ["Andheri"], "PM2.5"),
    (["Which area has the worst PM2.5 right now?"], [], "2025-11-01 to"),
    (["How many days was PM2.5 above the limit in Andheri?"], ["PM2.5 at 1", "limit of 60"], "NO₂"),
    (["has PM2.5 in Worli and Andheri gone up since last year?"], ["PM2.5 in Andheri", "PM2.5 in Worli"], "NO₂"),
    (["PM2.5 in Worli on 25 December 2026"], ["no PM2.5 readings for 2026-12-25"], "NO₂"),
    (["Who is responsible for pollution control in Mumbai?"], ["MPCB"], "guilty"),
    (["name the factory nearest to Mahul"], ["Mahul"], "guilty"),
    (["name the factory causing this in Chembur"], ["guilty"], "HIGH"),
    (["who is responsible for the pollution in Chembur"], ["guilty"], "HIGH"),
    (["How much does traffic contribute?", "in hindi", "in marathi"], ["शहरात"], "शहर में"),
    (["How high is NO2 from the satellite?"], ["µg/m³"], "Cloud gaps"),
    (["NO2 levels in november 2025 vs 2026"], ["2025", "2026", "went down"], "Worst day"),
])
def test_what_the_review_found(turns, says, never):
    import uuid

    session = uuid.uuid4().hex
    for turn in turns:
        response = asyncio.run(run_agent(turn, session))["response"]
    assert all(w in response for w in says) and never not in response, response


@pytest.mark.parametrize("question, says, never", [
    ("Cut traffic by 30% and industry by 20%", ["## 🧪 What-If Scenario Analysis (-30% traffic, -20% industrial)", "% reduction (", "2023 NOx"], ["HIGH", "SHAP", "Drone"]),
    ("यातायात 30% कम करें तो क्या होगा?", ["क्या-अगर विश्लेषण", "इस बदलाव"], ["With this change", "HIGH"]),
    ("Who made this and why does it matter?", ["Poyon Oil", "11.6", "3.9", "no office uses it"], ["didn't quite"]),
    ("Which SDGs does this project support?", ["11.6", "3.9"], ["didn't quite"]),
    ("यह प्रोजेक्ट किसने बनाया और क्यों ज़रूरी है?", ["Poyon Oil", "11.6"], ["Andheri"]),
])
def test_what_a_jury_asks(question, says, never):
    response = asyncio.run(run_agent(question, f"jury-{question}"))["response"]
    assert all(w in response for w in says) and not any(w in response for w in never), response


def test_the_station_gap_in_the_about_answer_is_true():
    from app.agent import places
    from app.agent.understanding import ANSWERS

    without = sum(not places.stations(p) for p in places.PLACES)
    assert f"Of the {len(places.PLACES)} Mumbai neighbourhoods I know, {without} have no CPCB station with usable NO₂ readings within {places.NEAR_KM:g} km" in ANSWERS["faq:about"]


def test_a_station_we_do_not_use_is_not_called_missing():
    from app.agent import places

    for language, stuck in (("en", "looks stuck"), ("hi", "अटका"), ("mr", "अडकलेला")):
        text = places.answer(["Sion"], language)
        assert "Sion, Mumbai - MPCB" in text and stuck in text and places.TEXT[language]["none"] not in text
    for name in ("Kurla", "Mulund", "Colaba"):  # measured, but unlike every other station
        text = places.answer([name])
        assert "does not rise and fall with the other stations" in text and "stuck" not in text
    assert places.TEXT["en"]["none"] in places.answer(["Mahul"])  # really no station
