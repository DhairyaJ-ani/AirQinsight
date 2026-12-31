import pytest
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# POST /api/v1/analyze/pinpoint — happy path
# ---------------------------------------------------------------------------


SITES = {"points": [
    {"name": "Far Works", "category": "FACTORY", "coordinates": [19.10, 72.87]},
    {"name": "Near Works", "category": "FACTORY", "coordinates": [19.08, 72.87]},
    {"name": "Outside Plant", "category": "POWER_PLANT", "coordinates": [19.30, 72.87]},
]}


@pytest.mark.asyncio
async def test_pinpoint_lists_real_sites_nearest_first(auth_client):
    with patch("app.services.pois_service.get_pois", return_value=SITES):
        with patch("app.api.v1.analyze.router.get_supabase", return_value=MagicMock()):
            response = await auth_client.post(
                "/api/v1/analyze/pinpoint", json={"lat": 19.07, "lon": 72.87, "radius_km": 5.0}
            )

    assert response.status_code == 200
    data = response.json()
    assert [(s["name"], s["distance_km"]) for s in data["sources"]] == [("Near Works", 1.1), ("Far Works", 3.3)]
    assert "%" not in data["summary"] and "attribution_weight" not in data["sources"][0]


# ---------------------------------------------------------------------------
# POST /api/v1/analyze/pinpoint — default radius
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pinpoint_default_radius(auth_client):
    """Request without radius_km uses the default value of 5.0."""
    with patch("app.services.pois_service.get_pois", return_value={"points": []}):
        with patch("app.api.v1.analyze.router.get_supabase", return_value=MagicMock()):
            response = await auth_client.post(
                "/api/v1/analyze/pinpoint",
                json={"lat": 28.61, "lon": 77.20},
            )

    assert response.status_code == 200
    assert response.json()["radius_km"] == 5.0
    assert response.json()["sources"] == []


# ---------------------------------------------------------------------------
# POST /api/v1/analyze/pinpoint — unauthenticated → 401
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pinpoint_unauthenticated(client):
    """Unauthenticated request returns 401."""
    response = await client.post(
        "/api/v1/analyze/pinpoint",
        json={"lat": 19.07, "lon": 72.87},
    )
    assert response.status_code == 401


# ---------------------------------------------------------------------------
# POST /api/v1/analyze/pinpoint — missing required fields → 422
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pinpoint_missing_lat(auth_client):
    """Request missing 'lat' field returns 422."""
    response = await auth_client.post(
        "/api/v1/analyze/pinpoint",
        json={"lon": 72.87},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_pinpoint_invalid_body(auth_client):
    """Request with wrong field types returns 422."""
    response = await auth_client.post(
        "/api/v1/analyze/pinpoint",
        json={"lat": "not-a-float", "lon": 72.87},
    )
    assert response.status_code == 422
