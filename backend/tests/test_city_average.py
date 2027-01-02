"""The city average is shown only with enough stations, from the measured model, at hours whose error is known."""
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest

from app.agent import translations
from app.services import station_forecast_service as service

LATEST = datetime(2027, 1, 2, 10)


def _city(n=8, model=service.CITY_MODEL):
    station = lambda i: {"name": f"S{i}", "lat": 19.0 + i / 100, "lon": 72.86, "value": 10.0 + i, "horizons": [  # noqa: E731
        {"hours": h, "valid_at": (LATEST + timedelta(hours=h)).isoformat(), "value": 20.0 + i + h} for h in (6, 18, 24)]}
    return {"model": model, "units": "µg/m³", "latest_reading": LATEST.isoformat(), "accuracy": {"rmse": [11, 12, 12]}, "stations": [station(i) for i in range(n)]}


def test_average_of_all_stations_without_the_24_hours():
    a = service.city_average("mumbai", _city())
    assert a["stations"] == 8 and a["value"] == 13.5
    assert [(h["hours"], h["value"], h["miss"]) for h in a["horizons"]] == [(6, 29.5, 3.8), (18, 41.5, 4.2)]


@pytest.mark.parametrize("result, pollutant", [(_city(7), "no2"), (_city(model="ConvLSTM"), "no2"), (_city(), "pm10")])
def test_no_average_without_a_known_error(result, pollutant):
    assert service.city_average("mumbai", result, pollutant) is None


def test_every_shown_step_beats_the_usual_level_of_that_hour():
    assert all(ours < usual for steps in service.CITY_MISS.values() for ours, usual in steps.values())


@pytest.mark.asyncio
async def test_the_panel_gets_the_average(auth_client):
    with patch.object(service, "_city_forecast", return_value=_city()):
        r = (await auth_client.get("/api/v1/trends/station", params={"lat": 19.02, "lon": 72.86})).json()
    assert r["city"] == "mumbai" and r["city_average"]["value"] == 13.5 and r["station"]["name"] == "S2"


@pytest.mark.parametrize("language", ["hi", "mr"])
def test_the_chat_gives_the_error_of_the_average(language):
    with patch.object(service, "_city_forecast", return_value=_city()):
        text, _ = service.forecast_text((72.77, 18.88, 73.12, 19.32), LATEST + timedelta(hours=1))
        near, _ = service.forecast_text((72.85, 19.01, 72.87, 19.03), LATEST + timedelta(hours=1))
    line = "Typical error for the city average 18 h after the readings: ±4 µg/m³ (±5 if we took the usual level of that hour)."
    assert line in text and "city average" not in near
    assert "Typical" not in translations.translate(line, language)
