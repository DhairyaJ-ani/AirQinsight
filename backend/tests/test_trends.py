import os
import pytest
from unittest.mock import MagicMock, patch


def fake_forecast(lat, lon, hours, **kwargs):
    """Stand-in for ml_engine.service.forecast_point (no Earth Engine in unit tests)."""
    return {
        "lat": lat, "lon": lon, "hours": hours, "base_date": "2024-01-15", "current_no2": 55.0,
        "predictions": [
            {"hour": h, "no2_concentration": 50.0 - h * 0.5, "wind_speed": 3.2,
             "wind_direction": 250.0, "confidence": 0.5}
            for h in range(3, hours + 1, 3)
        ],
    }


# ---------------------------------------------------------------------------
# GET /api/v1/trends/predict — happy path (hours=6)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_predict_success(auth_client):
    """Authenticated request with valid hours returns correct number of predictions."""
    mock_supabase = MagicMock()

    with patch("app.services.activity_service.log_activity"):
        with patch("app.api.v1.trends.router.get_supabase", return_value=mock_supabase):
            with patch("app.services.trends_service.forecast_point", side_effect=fake_forecast):
                response = await auth_client.get(
                    "/api/v1/trends/predict",
                    params={"lat": 19.07, "lon": 72.87, "hours": 6},
                )

    assert response.status_code == 200
    data = response.json()
    assert data["lat"] == 19.07
    assert data["lon"] == 72.87
    assert data["hours"] == 6
    # 6 hours / 3 = 2 prediction intervals
    assert len(data["predictions"]) == 2
    for pred in data["predictions"]:
        assert "hour" in pred
        assert "no2_concentration" in pred
        assert 40.0 <= pred["no2_concentration"] <= 160.0 or pred["no2_concentration"] > 0
        assert "wind_speed" in pred
        assert "wind_direction" in pred
        assert "confidence" in pred


# ---------------------------------------------------------------------------
# GET /api/v1/trends/predict — happy path (hours=24)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_predict_24_hours(auth_client):
    """24-hour forecast returns 8 prediction intervals."""
    mock_supabase = MagicMock()

    with patch("app.services.activity_service.log_activity"):
        with patch("app.api.v1.trends.router.get_supabase", return_value=mock_supabase):
            with patch("app.services.trends_service.forecast_point", side_effect=fake_forecast):
                response = await auth_client.get(
                    "/api/v1/trends/predict",
                    params={"lat": 28.61, "lon": 77.20, "hours": 24},
                )

    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 8


# ---------------------------------------------------------------------------
# GET /api/v1/trends/predict — unauthenticated → 401
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_predict_unauthenticated(client):
    """Unauthenticated request returns 401."""
    response = await client.get(
        "/api/v1/trends/predict",
        params={"lat": 19.07, "lon": 72.87, "hours": 6},
    )
    assert response.status_code == 401


# ---------------------------------------------------------------------------
# GET /api/v1/trends/predict — invalid hours value → 422
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_predict_invalid_hours(auth_client):
    """Request with hours=5 (not in allowed set) returns 422."""
    mock_supabase = MagicMock()

    with patch("app.api.v1.trends.router.get_supabase", return_value=mock_supabase):
        response = await auth_client.get(
            "/api/v1/trends/predict",
            params={"lat": 19.07, "lon": 72.87, "hours": 5},
        )

    assert response.status_code == 422


# ---------------------------------------------------------------------------
# GET /api/v1/trends/predict — missing lat/lon → 422
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_predict_missing_params(auth_client):
    """Request missing required lat parameter returns 422."""
    response = await auth_client.get(
        "/api/v1/trends/predict",
        params={"lon": 72.87, "hours": 6},
    )
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# GET /api/v1/trends/station - live forecast at the nearest CPCB station
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_station_forecast_picks_the_nearest_station(auth_client):
    station = lambda name, lat, lon: {"name": name, "lat": lat, "lon": lon, "value": 30.0, "horizons": []}  # noqa: E731
    result = {"model": "convlstm", "stations": [station("Far", 19.25, 72.86), station("Near", 19.06, 72.86)]}
    with patch("app.services.station_forecast_service._city_forecast", return_value=result):
        response = await auth_client.get("/api/v1/trends/station", params={"lat": 19.07, "lon": 72.87})
    assert response.status_code == 200
    assert response.json()["station"]["name"] == "Near"
    assert response.json()["station"]["distance_km"] == pytest.approx(1.5, abs=0.1)


@pytest.mark.asyncio
async def test_station_forecast_errors_are_clear(auth_client, monkeypatch, tmp_path):
    monkeypatch.setattr("app.services.station_forecast_service.LIVE_DIR", tmp_path)
    outside = await auth_client.get("/api/v1/trends/station", params={"lat": 13.0, "lon": 77.6})
    assert outside.status_code == 404
    failed = MagicMock(returncode=1, stderr="boom")
    with patch("app.services.station_forecast_service.subprocess.run", return_value=failed):
        response = await auth_client.get("/api/v1/trends/station", params={"lat": 19.07, "lon": 72.87})
    assert response.status_code == 503
    assert "boom" not in response.text


def test_convlstm_takes_over_when_the_best_model_fails(monkeypatch, tmp_path):
    from app.services import station_forecast_service as service

    used = []

    def run(command, **_):
        used.append(command[2].rsplit(".", 1)[1])
        return MagicMock(returncode=int(used[-1] == "station_trees"), stderr="", stdout='{"model": "ConvLSTM"}')

    monkeypatch.setattr(service, "LIVE_DIR", tmp_path)
    monkeypatch.setattr(service, "_failed", {})
    monkeypatch.setattr(service.subprocess, "run", run)
    assert service._city_forecast("mumbai") == {"model": "ConvLSTM"}
    assert used == ["station_trees", "station_convlstm"]
    service._city_forecast("mumbai")
    assert len(used) == 2  # answered from the stored copy

    os.utime(tmp_path / "mumbai_no2.json", (0, 0))
    monkeypatch.setattr(service.subprocess, "run", lambda *_, **__: used.append("down") or MagicMock(returncode=1, stderr=""))
    assert service._city_forecast("mumbai") == {"model": "ConvLSTM"}  # feed down: the older readings
    assert service._city_forecast("mumbai") and used[2:] == ["down", "down"]  # and no new attempt at once


@pytest.mark.asyncio
async def test_live_map_joins_readings_and_forecast(auth_client):
    def station(lat, lon, value, later):
        return {"name": "S", "lat": lat, "lon": lon, "value": value, "recent": [None, value, value],
                "horizons": [{"hours": h, "value": later} for h in (1, 3)]}

    result = {"model": "M", "units": "µg/m³", "accuracy": {}, "latest_reading": "2026-12-30T21:00:00",
              "stations": [station(18.9, 72.8, 10.0, 40.0), station(19.3, 73.1, 50.0, 80.0), station(19.3, 72.8, 30.0, 60.0)]}
    with patch("app.services.station_forecast_service._city_forecast", return_value=result):
        response = await auth_client.get("/api/v1/trends/live-map", params={"city": "mumbai"})
        unknown = await auth_client.get("/api/v1/trends/live-map", params={"city": "pune"})
    assert unknown.status_code == 422
    out = response.json()
    assert [f["time"][11:13] for f in out["frames"]] == ["20", "21", "22", "23", "00"]  # the hour nobody reported is left out
    assert [f["forecast"] for f in out["frames"]] == [False, False, True, True, True]
    assert out["frames"][3]["stations"] == [40.0, 80.0, 60.0]
    now = out["frames"][1]["values"]
    assert len(now) == out["width"] * out["height"] and 10 < min(now) and max(now) < 50
    south_west, north_east = now[-out["width"]], now[out["width"] - 1]
    assert south_west < now[0] < north_east  # rows run from north to south
    assert out["may_stay_high"]["judged"] == 0  # three hours are no daily average


def test_a_station_above_the_limit_all_day_may_stay_high():
    import numpy as np
    import pandas as pd
    from app.services.station_forecast_service import _may_stay_high
    from ml_engine.report.next_day import measure

    wave = np.tile([-5.0, 5.0], 12)
    past = np.column_stack([wave + 90, wave + 70, np.full(24, 200.0), np.where(np.arange(24) < 7, np.nan, wave + 120)])
    out = _may_stay_high("mumbai", past)  # the third is a stuck sensor, the fourth has 17 readings
    assert out["stations"] == [{"index": 0, "mean": 90.0}] and out["judged"] == 2

    days = np.concatenate([np.full(24, v) + wave for v in (100, 100, 50, 100)])
    got = measure(pd.DataFrame({"a": days}))
    assert 0 < got["right"] < 100 and 0 < got["found"] < 100


# ---------------------------------------------------------------------------
# POST /api/v1/trends/export
# ---------------------------------------------------------------------------

EXPORT = {
    "lat": 18.9882, "lon": 72.82186, "date": "2026-12-19", "name": "=1+1 Pinpoint",
    "sites": [{"id": "a", "name": "Mahul Refinery", "category": "FACTORY", "lat": 19.01, "lon": 72.9},
              {"id": "b", "name": "Coastal Road", "category": "CONSTRUCTION_SITE", "lat": 19.0, "lon": 72.815}],
}


@pytest.mark.asyncio
@pytest.mark.parametrize("pollutant", ["no2", "pm25"])
async def test_export_is_a_readable_workbook(auth_client, pollutant):
    import io

    from openpyxl import load_workbook

    with patch("app.services.station_forecast_service.nearest_station_forecast", side_effect=RuntimeError("feed down")):
        response = await auth_client.post("/api/v1/trends/export", json={**EXPORT, "pollutant": pollutant})
    assert response.status_code == 200
    book = load_workbook(io.BytesIO(response.content))
    summary = book["Summary"]
    assert ("NO₂" if pollutant == "no2" else "PM2.5") in summary["A1"].value
    assert summary["B4"].value == "=1+1 Pinpoint" and summary["B4"].data_type == "s"  # text, not a formula
    sites = [row for row in book["Nearby sites"].iter_rows(min_row=2, max_row=3, values_only=True)]
    assert [s[0] for s in sites] == ["Coastal Road", "Mahul Refinery"]  # nearest first
    assert sites[0][3] == ("Too close to tell" if pollutant == "no2" else "Not checked")


@pytest.mark.asyncio
async def test_export_outside_the_map_is_404(auth_client):
    response = await auth_client.post("/api/v1/trends/export", json={**EXPORT, "lat": 28.6, "lon": 77.2})
    assert response.status_code == 404
