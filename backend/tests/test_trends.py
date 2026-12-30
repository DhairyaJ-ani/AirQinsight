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
async def test_station_forecast_errors_are_clear(auth_client):
    outside = await auth_client.get("/api/v1/trends/station", params={"lat": 13.0, "lon": 77.6})
    assert outside.status_code == 404
    failed = MagicMock(returncode=1, stderr="boom")
    with patch("app.services.station_forecast_service.subprocess.run", return_value=failed):
        response = await auth_client.get("/api/v1/trends/station", params={"lat": 19.07, "lon": 72.87})
    assert response.status_code == 503
    assert "boom" not in response.text


def test_convlstm_takes_over_when_the_best_model_fails(monkeypatch):
    from app.services import station_forecast_service as service

    used = []

    def run(command, **_):
        used.append(command[2].rsplit(".", 1)[1])
        return MagicMock(returncode=int(used[-1] == "station_trees"), stderr="", stdout='{"model": "ConvLSTM"}')

    monkeypatch.setattr(service, "_cache", {})
    monkeypatch.setattr(service.subprocess, "run", run)
    assert service._city_forecast("mumbai") == {"model": "ConvLSTM"}
    assert used == ["station_trees", "station_convlstm"]
