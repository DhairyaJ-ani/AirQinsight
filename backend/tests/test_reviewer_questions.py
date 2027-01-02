"""Questions an independent reviewer asked and got a wrong or no answer to (2 January 2027)."""

import pandas as pd
import pytest

from app.agent import places
from app.agent.graph import run_agent
from app.agent.parser import parse_intent


async def _ask(question):
    return (await parse_intent({"user_query": question, "history": []}))["response"]


@pytest.fixture
def live(monkeypatch):
    from app.services import station_forecast_service

    near, (lat, lon) = places.stations("Chembur")[0], places.PLACES["Chembur"][:2]
    rows = pd.DataFrame([{"sensor_id": near["sensor_id"], "name": "Chembur, Mumbai - MPCB", "lat": lat, "lon": lon, "value": 45.0, "recent": [45.0] * 24},
                         {"sensor_id": 1, "name": "Byculla, Mumbai - BMC", "lat": 18.97, "lon": 72.83, "value": 85.0, "recent": [85.0] * 24}])
    monkeypatch.setattr(station_forecast_service, "live_stations", lambda pollutant: ("2027-01-02T10:00:00+05:30", rows))


def test_the_city_right_now_is_the_mean_of_the_stations(live):
    text = places.city_now("en")
    assert "**65 µg/m³** on average at 2 stations" in text and "Byculla (85), Chembur (45)" in text and "02 Jan 10:00" in text
    assert "मुंबई" in places.city_now("hi") and "मुंबई" in places.city_now("mr")


@pytest.mark.asyncio
async def test_right_now_is_answered_with_the_live_station(live):
    text = await _ask("What is the NO2 in Chembur right now?")
    assert "45 µg/m³" in text and "Nov-Dec" not in text


@pytest.mark.asyncio
async def test_a_comparison_uses_the_months_that_were_asked():
    text = await _ask("Compare Chembur and Bandra Kurla Complex in December 2025")
    headline = text.split("\n")[0]
    assert "December 2025" in headline and "Nov-Dec 2026" not in headline
    assert "Nov-Dec 2026" in (await _ask("Compare Chembur and Bandra Kurla Complex")).split("\n")[0]
    assert "µg/m³" not in (await _ask("Compare Chembur and Bandra Kurla Complex in March 2025")).split("\n")[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("question, expected", [
    ("Which station in Mumbai had the highest NO2 on average in 2025?", "Chakala"),
    ("What did your mobile sensor unit find between Sion and Chembur on 1 January 2027?", "found no hotspot"),
    ("Did your sensor drive find any hotspot?", "found no hotspot"),
    ("Which schools near Chembur are exposed to high NO2?", "school"),
    ("Did banning trucks in Mumbai in 2025 reduce NO2?", "ban"),
])
async def test_each_question_gets_its_own_answer(question, expected):
    assert expected in await _ask(question)


@pytest.mark.asyncio
async def test_which_cause_after_a_case_file_stays_with_the_place():
    await run_agent("Where should I check first near Worli on 2025-11-23?", "cause-1")
    out = (await run_agent("Which of those causes is most likely?", "cause-1"))["response"]
    assert "Worli" in out and "2025-11-23" in out


def test_the_what_if_names_the_stations_above_the_limit_that_day():
    from app.models.simulator import SimulatorRunRequest
    from app.services.simulator_service import simulate

    impact = simulate(SimulatorRunRequest(bbox="72.77,18.88,73.12,19.32", observation_date="2025-12-28"))["impact"]
    assert len(impact["stations_above"]) == 3 and "3 of 18 CPCB station(s)" in impact["executive_summary"]


@pytest.mark.asyncio
@pytest.mark.parametrize("question", ["I live in Chembur. Which month had the worst NO2?", "We live near Chembur, is the map accurate there?",
                                      "I live in Chembur, why is the air bad there?", "I currently live in Chembur. Which month had the worst NO2?",
                                      "I now live in Chembur, why is the air bad there?"])
async def test_living_somewhere_is_not_a_question_for_live_readings(live, question):
    assert "02 Jan 10:00" not in ((await _ask(question)) or "")


@pytest.mark.asyncio
@pytest.mark.parametrize("question", ["Show live NO2 in Chembur", "live air quality Chembur", "I live in Chembur, how is the air right now?",
                                      "Show NO2 live in Chembur", "Is the NO2 live in Chembur?", "What are the currently live readings in Chembur?", "I currently live in Chembur, how is the air today?"])
async def test_live_readings_are_still_given_when_asked(live, question):
    assert "02 Jan 10:00" in await _ask(question)


def test_one_feed_that_is_down_does_not_hide_the_other(live, monkeypatch):
    from app.services import station_forecast_service as service

    working = service.live_stations

    def only_no2(pollutant):
        if pollutant == "pm25":
            raise OSError("feed down")
        return working(pollutant)

    monkeypatch.setattr(service, "live_stations", only_no2)
    for language, said in (("en", "PM2.5: no live reading right now"), ("hi", "PM2.5: अभी कोई लाइव रीडिंग नहीं"), ("mr", "PM2.5: सध्या लाइव्ह रीडिंग नाही")):
        assert "45 µg/m³" in (text := places.now(["Chembur"], ["pm25", "no2"], language)) and said in text
        assert "65 µg/m³" in (text := places.city_now(language)) and said in text
    assert places.now(["Chembur"], ["pm25"]) is None


@pytest.mark.asyncio
async def test_a_ranking_over_two_years_gives_both():
    text = await _ask("Which areas had the most NO2 in 2025 and 2026?")
    assert "2025-11-01 to 2025-12-31" in text and "2026-11-01 to" in text


@pytest.mark.asyncio
async def test_the_last_day_of_the_city_says_which_feed_is_missing(monkeypatch):
    from app.agent import parser

    monkeypatch.setattr(parser, "answer_text", lambda text, *a: "NO2 line\n\n" if text == "{no2_now}" else "")
    text = await _ask("How is the air in Mumbai right now?")
    assert "NO2 line" in text and "PM2.5: no live reading right now" in text


@pytest.mark.asyncio
@pytest.mark.parametrize("years", ["between 2019 and 2026", "from 2019 to 2026", "2019-2026"])
async def test_a_range_of_years_includes_the_ones_in_between(years):
    text = await _ask(f"Which areas had the most NO2 {years}?")
    assert "no data for 2019" in text and "no data for 2022" not in text and "2025-11-01 to 2025-12-31" in text and "2026-11-01 to" in text
