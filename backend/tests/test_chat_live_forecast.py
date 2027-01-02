"""Live station forecast in the chat's forecast answers."""

from datetime import datetime, timedelta
from unittest.mock import patch

import pytest

from app.agent.graph import run_agent
from app.services import station_forecast_service as service

LATEST = datetime.now().replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)
MUMBAI, SHIVAJI_PARK = (72.77, 18.88, 73.12, 19.32), (72.825, 19.015, 72.85, 19.038)


def _station(name, lat, lon, value, later):
    return {"name": name, "lat": lat, "lon": lon, "value": value, "horizons": [
        {"hours": h, "valid_at": (LATEST + timedelta(hours=h)).isoformat(), "value": later} for h in (1, 2, 3, 6)]}


CITY = {"model": "XGBoost + LightGBM", "latest_reading": LATEST.isoformat(), "accuracy": {"rmse": [8, 10, 11, 12]},
        "stations": [_station("Dadar, Mumbai - BMC", 19.03, 72.84, 30.0, 50.0), _station("Borivali", 19.23, 72.86, 10.0, 20.0)]}


@pytest.fixture(autouse=True)
def live():
    with patch.object(service, "_city_forecast", return_value=CITY) as mock:
        yield mock


def test_city_average_or_nearest_station_and_only_future_hours():
    now = LATEST + timedelta(hours=2, minutes=30)
    text, trend = service.forecast_text(MUMBAI, now)
    assert "average of 2 CPCB stations" in text and "20 µg/m³ (latest" in text and trend == "rising"
    assert text.count("expected\n") == 2  # +3 h and +6 h; +1 h and +2 h have passed
    assert "Dadar (50)" in text and "±12" in text
    text, _ = service.forecast_text(SHIVAJI_PARK, now)
    assert "Dadar CPCB station (" in text and "Borivali" not in text
    with pytest.raises(LookupError):
        service.forecast_text(MUMBAI, LATEST + timedelta(hours=7))


@pytest.mark.asyncio
async def test_forecast_question_needs_no_date_and_claims_no_compliance():
    out = await run_agent("Forecast air quality in Mumbai for 6 hours", "live-1")
    assert "NO₂ forecast from CPCB" in out["response"]
    assert "WITHIN LIMITS" not in out["response"] and "NOT ASSESSED" in out["response"]
    assert next(c for c in out["mission_cards"] if c["type"] == "forecast")["trend"] == "rising"
    assert next(c for c in out["mission_cards"] if c["type"] == "drone")["weather_ok"] is None  # never checked


@pytest.mark.asyncio
async def test_past_day_and_other_cities_get_no_live_forecast(live):
    with patch("app.agent.tools.TOOL_MAP", {}):
        past = await run_agent("Forecast Mumbai on 2025-11-20", "live-2")
    assert "NO₂ forecast from CPCB" not in past["response"]
    assert "observation date" in (await run_agent("Forecast Pune", "live-3"))["response"]
    live.assert_not_called()


@pytest.mark.asyncio
async def test_feed_outage_does_not_break_the_answer(live):
    live.side_effect = RuntimeError("down")
    out = await run_agent("Forecast Mumbai", "live-4")
    assert "not available right now" in out["response"] and "down" not in out["response"]


@pytest.mark.asyncio
async def test_today_and_follow_up_skip_the_slow_map_run():
    with patch("app.services.reports_service.analyse_area") as map_run:
        today = await run_agent("Forecast Mumbai today", "live-5")
        with patch("app.agent.tools.TOOL_MAP", {}):
            await run_agent("Forecast Mumbai on 2025-11-20", "live-6")
        after = await run_agent("Forecast Mumbai", "live-6")
    assert "NO₂ forecast from CPCB" in today["response"] and "NO₂ forecast from CPCB" in after["response"]
    map_run.assert_not_called()


@pytest.mark.asyncio
async def test_today_without_live_forecast_asks_for_a_past_date():
    with patch("app.services.reports_service.analyse_area") as map_run:
        await run_agent("Forecast Mumbai today", "live-7")
        out = await run_agent("Forecast Pune", "live-7")  # the session still holds today's date
    assert "past date" in out["response"]
    map_run.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(("mean", "status"), [(31.0, "EXCEEDED"), (20.0, "NOT CONFIRMED")])
async def test_who_status_compares_the_area_average(mean, status):
    from app.agent.specialists import compliance_agent

    out = await compliance_agent({"analysis_result": {"severity": "normal"},
                                  "tool_results": {"analysis": {"status": "success", "data": {"current": {"mean": mean}}}}})
    assert out["compliance_result"]["who_status"] == status
    assert out["compliance_result"]["cpcb_status"] == "NOT CONFIRMED"


FACTS = {"date": "2025-11-20", "area": {"bbox": [72.77, 18.865, 73.12, 19.32]}, "forecast": {
    "wind_speed": 1.8, "wind_from_deg": 333, "alerts": [{"code": "no_exceedance", "level": "info", "hours": 24, "share": 0.0}],
    "horizons": [{"hours": 3, "mean": 28.9, "max": 41.2}, {"hours": 24, "mean": 28.7, "max": 35.7}]}}


@pytest.mark.asyncio
async def test_past_day_shows_the_map_forecast_and_which_map_it_used():
    with patch("app.services.reports_service.analyse_area", return_value=FACTS):
        same = await run_agent("Forecast Mumbai on 2025-11-20", "live-8")
        other = await run_agent("Forecast Mumbai on 2025-11-25", "live-9")
    assert "+3 h: average 29 µg/m³, highest spot 41 µg/m³" in same["response"] and "no map for" not in same["response"]
    assert "no map for 25 Nov 2025" in other["response"] and "from **20 Nov 2025**" in other["response"]
    card = next(c for c in same["mission_cards"] if c["type"] == "forecast")
    assert card["wind_speed"] == 1.8 and card["alert_count"] == 0 and "**" not in card["summary"]


@pytest.mark.asyncio
async def test_place_without_any_map_says_it_is_being_made():
    with patch("app.services.reports_service.analyse_area",
               side_effect=RuntimeError("No model output for this area yet: processing")):
        out = await run_agent("Forecast Jaipur on 2025-11-20", "live-10")
    assert "is being made now" in out["response"]


@pytest.mark.asyncio
@pytest.mark.parametrize("question, pollutant, name", [
    ("What will pm 2.5 be in Mumbai tomorrow?", "pm25", "PM2.5"), ("कल दिल्ली में पीएम २.५ कैसा रहेगा?", "pm25", "PM2.5"),
    ("Forecast SO2 in Mumbai", "so2", "SO₂"), ("Forecast Mumbai", "no2", "NO₂")])
async def test_the_answer_is_about_the_pollutant_asked_for(live, question, pollutant, name):
    out = await run_agent(question, f"live-{pollutant}-{len(question)}")
    assert live.call_args.args[1] == pollutant
    assert name in out["response"] and (pollutant == "no2" or "NO₂" not in out["response"])


@pytest.mark.asyncio
async def test_readings_without_a_forecast_and_no2_analysis_say_so(live):
    live.return_value = {**CITY, "stations": [{**s, "horizons": []} for s in CITY["stations"]]}
    out = await run_agent("Forecast ozone in Mumbai", "live-o3")
    assert "no forecast for O₃ yet" in out["response"] and "20 µg/m³ (latest" in out["response"]
    with patch("app.agent.tools.TOOL_MAP", {}):
        out = await run_agent("Analyse PM10 in Mumbai on 2025-11-20", "live-o3")
    assert "This analysis is about NO₂: there are no PM10 maps" in out["response"]


DAY = {**CITY, "stations": [{**s, "recent": [mean - 10] * 12 + [mean + 10] * 12} for s, mean in zip(CITY["stations"], (90.0, 20.0))]}


@pytest.mark.asyncio
@pytest.mark.parametrize("language, question", [
    ("en", "Forecast Mumbai"), ("hi", "कल मुंबई में हवा कैसी रहेगी?"), ("mr", "उद्या मुंबईत हवा कशी असेल?")])
async def test_a_live_question_gets_the_measured_day_and_the_limits(live, language, question):
    from tests.test_chat_translations import _english

    live.return_value = DAY
    out = await run_agent(question, f"day-{language}")
    card = next(c for c in out["mission_cards"] if c["type"] == "compliance")
    assert card["cpcb_status"] == card["who_status"] == "EXCEEDED"  # Dadar's 90 is above 80 and 25, Borivali's 20 is not
    assert "Dadar (90)" in out["response"]
    if language == "en":
        assert "Average: 55 µg/m³" in out["response"] and "1 of 2 station(s) above the CPCB limit" in out["response"]
    else:
        assert not _english(out["response"])


@pytest.mark.asyncio
@pytest.mark.parametrize("language, question", [
    ("en", "Forecast Mumbai"), ("hi", "कल मुंबई में हवा कैसी रहेगी?"), ("mr", "उद्या मुंबईत हवा कशी असेल?")])
async def test_the_chat_warns_like_the_map_with_the_hit_rate(live, language, question):
    from ml_engine.report.next_day import MEASURED
    from tests.test_chat_translations import _english

    live.return_value = DAY
    high = (await run_agent(question, f"warn-{language}"))["response"]
    live.return_value = {**CITY, "stations": [{**s, "recent": [15.0, 25.0] * 12} for s in CITY["stations"]]}
    calm = (await run_agent(question, f"calm-{language}"))["response"]
    for text in (high, calm):
        assert f"{MEASURED['mumbai']['right']}%" in text and f"{MEASURED['mumbai']['found']}%" in text
        assert language == "en" or not _english(text)
    if language == "en":
        assert "may stay high until" in high and "at: Dadar (90)." in high
        assert "may stay high" not in calm and "none of the 2 station(s)" in calm


def test_the_answer_says_when_it_ends_before_the_day_asked_about():
    now, end = LATEST + timedelta(hours=2), LATEST + timedelta(hours=6)
    first = lambda until: service.forecast_text(MUMBAI, now, "no2", until)[0].split("\n")[0]  # noqa: E731
    after = first(str((end + timedelta(days=1)).date()))
    assert "It does not reach" in after and "6 hours after" in after
    assert first(None).startswith("NO₂ forecast") and first(str(now.date())).startswith("NO₂ forecast")
    late = LATEST.replace(hour=20)  # its 6 hours end at 02:00 the next day
    stations = [{**s, "horizons": [{**h, "valid_at": (late + timedelta(hours=h["hours"])).isoformat()} for h in s["horizons"]]}
                for s in CITY["stations"]]
    with patch.object(service, "_city_forecast", return_value={**CITY, "latest_reading": late.isoformat(), "stations": stations}):
        text = service.forecast_text(MUMBAI, late, "no2", str((late + timedelta(days=1)).date()))[0]
    assert "It covers only part of" in text.split("\n")[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("language, question, days", [
    ("en", "Forecast Mumbai for the day after tomorrow", 2), ("en", "What will the air be like in Mumbai next week?", 7),
    ("en", "Forecast Mumbai for the next 3 days", 3), ("hi", "परसों मुंबई की हवा कैसी रहेगी?", 2), ("mr", "परवा मुंबईत हवा कशी असेल?", 2)])
async def test_days_the_forecast_does_not_reach_are_named(language, question, days):
    from zoneinfo import ZoneInfo

    from app.agent.parser import asked_until
    from tests.test_chat_translations import _english

    asked = datetime.now(ZoneInfo("Asia/Kolkata")) + timedelta(days=days)
    assert asked_until(question) == str(asked.date())
    response = (await run_agent(question, f"reach-{days}-{language}"))["response"]
    if language == "en":
        assert f"It does not reach {asked:%d %b}." in response
    else:
        assert ("तक नहीं पहुँचता" if language == "hi" else "पर्यंत पोहोचत नाही") in response and not _english(response)


def test_the_warning_is_for_no2_and_needs_readings():
    now = LATEST + timedelta(hours=2)
    assert "Too few CPCB readings" in service.forecast_text(MUMBAI, now)[0]
    assert "warning" not in service.forecast_text(MUMBAI, now, "pm25")[0]


def test_a_day_needs_enough_hours_and_ozone_has_no_daily_limit(live):
    live.return_value = {**CITY, "stations": [{**s, "recent": [None] * 10 + [50.0] * 14} for s in CITY["stations"]]}
    assert service.last_day(MUMBAI) is None
    live.return_value = DAY
    near = service.last_day(SHIVAJI_PARK, "o3")
    assert [s["name"] for s in near["stations"]] == ["Dadar"] and not near["whole_city"] and near["worst"][1] == 100


def test_station_answer_shows_readings_not_empty_map_counts():
    from app.agent.mission_controller import _analysis_card

    day = {"mean": 75.4, "stations": [{}, {}], "worst": ("04:00", 93)}
    analysis = {"severity": "critical", "anomalies": [], "hotspots": []}
    assert _analysis_card(analysis, day)["station_day"] == {"mean": 75.4, "stations": 2, "worst": 93, "worst_at": "04:00"}
    assert _analysis_card(analysis)["station_day"] is None  # a map was searched: its counts are real
