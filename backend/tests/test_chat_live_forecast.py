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
    assert "Live NO₂ forecast" in out["response"]
    assert "WITHIN LIMITS" not in out["response"] and "NOT ASSESSED" in out["response"]
    assert next(c for c in out["mission_cards"] if c["type"] == "forecast")["trend"] == "rising"
    assert next(c for c in out["mission_cards"] if c["type"] == "drone")["weather_ok"] is None  # never checked


@pytest.mark.asyncio
async def test_past_day_and_other_cities_get_no_live_forecast(live):
    with patch("app.agent.tools.TOOL_MAP", {}):
        past = await run_agent("Forecast Mumbai on 2025-11-20", "live-2")
    assert "Live NO₂ forecast" not in past["response"]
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
    assert "Live NO₂ forecast" in today["response"] and "Live NO₂ forecast" in after["response"]
    map_run.assert_not_called()


@pytest.mark.asyncio
async def test_today_without_live_forecast_asks_for_a_past_date():
    with patch("app.services.reports_service.analyse_area") as map_run:
        await run_agent("Forecast Mumbai today", "live-7")
        out = await run_agent("Forecast Pune", "live-7")  # the session still holds today's date
    assert "past date" in out["response"]
    map_run.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(("mean", "status"), [(31.0, "EXCEEDED"), (20.0, "WITHIN LIMITS")])
async def test_who_status_compares_the_area_average(mean, status):
    from app.agent.specialists import compliance_agent

    out = await compliance_agent({"analysis_result": {"severity": "normal"},
                                  "tool_results": {"analysis": {"status": "success", "data": {"current": {"mean": mean}}}}})
    assert out["compliance_result"]["who_status"] == status
    assert out["compliance_result"]["cpcb_status"] == "WITHIN LIMITS"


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
