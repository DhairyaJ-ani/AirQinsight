import numpy as np
import pytest

from app.services import site_evidence

URL = "/api/v1/analyze/source-assessment"
SION = {"lat": 19.0492, "lon": 72.8831, "source_name": "Plant", "source_category": "POWER_PLANT"}


async def _ask(client, **params):
    response = await client.get(URL, params={**SION, "date": "2025-11-01", **params})
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.asyncio
async def test_a_cloudy_cell_shows_the_maps_estimate_and_its_error(auth_client):
    out = await _ask(auth_client)
    assert out["data_availability"] == "estimated" and out["local_value"] > 0 and out["typical_error"] == 27
    assert "estimated" in out["agent_interpretation"]["checks"][0]["text"]
    assert (await _ask(auth_client, date="2025-11-23"))["typical_error"] is None


@pytest.mark.asyncio
async def test_the_answer_rests_on_two_years_and_names_what_it_measured(auth_client):
    agent = (await _ask(auth_client, lat=19.0365, lon=72.8954, date="2025-11-23"))["agent_interpretation"]
    names = [c["name"] for c in agent["checks"]]
    assert {"Pattern over two years", "That day against its usual level", "CPCB station that day"} <= set(names)
    assert "62 µg/m³" in agent["checks"][-1]["text"] and "column" in agent["measures"]
    assert agent["confidence_level"] in ("high", "moderate") and "first year" in agent["confidence_reason"]


@pytest.mark.asyncio
async def test_a_site_shows_its_250_m_cell_like_the_pin_does(auth_client):
    out = await _ask(auth_client, lat=18.983, lon=72.843, date="2026-12-19")
    assert out["cell"] == site_evidence.cell_drivers(18.983, 72.843, "2026-12-19") and out["cell"]["value"] > 0
    assert "250 m" in out["agent_interpretation"]["measures"] and "not a measurement" in out["agent_interpretation"]["limitations"][0]
    pm = await _ask(auth_client, pollutant="pm25")
    assert pm["cell"] is None and "250 m" not in str(pm["agent_interpretation"])


def test_pattern_needs_enough_clear_days_and_counts_them(monkeypatch):
    stack = np.full((30, 5, 5), 100.0)
    stack[:24, 2, 2], stack[24:, 2, 2], stack[:, 0, 0] = 150, 50, np.nan
    monkeypatch.setattr(site_evidence, "_history", lambda: ([], stack, None, None))
    site_evidence.pattern.cache_clear()
    assert site_evidence.pattern(2, 2) == ("above", 24, 30)
    assert site_evidence.pattern(0, 0)[0] is None
    stack[:24, 2, 2], stack[24:, 2, 2] = 50, 150
    site_evidence.pattern.cache_clear()
    assert site_evidence.pattern(2, 2) == ("below", 6, 30)
    site_evidence.pattern.cache_clear()
    assert site_evidence.is_clear(24, 30) and not site_evidence.is_clear(66, 100)


def test_two_years_match_the_uploaded_maps():
    dates, history, *_ = site_evidence._history()
    days, uploaded, _ = site_evidence._days("no2")
    np.testing.assert_allclose(history[[dates.index(d) for d in days]], uploaded, rtol=1e-3)


@pytest.mark.asyncio
async def test_other_pollutants_outside_places_and_unknown_days(auth_client):
    pm = (await _ask(auth_client, pollutant="pm25"))["agent_interpretation"]
    assert pm["confidence_level"] == "city-level" and "too coarse" in pm["attribution_statement"]
    outside = await _ask(auth_client, lat=28.6, lon=77.2)
    assert outside["data_availability"] == "out_of_extent" and outside["agent_interpretation"]["confidence_level"] == "insufficient"
    assert (await auth_client.get(URL, params={**SION, "date": "2024-01-01"})).status_code == 404


@pytest.mark.asyncio
async def test_a_station_silent_that_day_is_skipped(auth_client):
    sewri = (await _ask(auth_client, lat=18.9871, lon=72.8580))["ground_station"]
    assert sewri["reading"] is not None and sewri["station"] != "Sewri"


@pytest.mark.asyncio
async def test_a_borderline_place_is_neither_blamed_nor_cleared(auth_client):
    agent = (await _ask(auth_client, lat=19.0154, lon=72.8495, date="2025-12-31"))["agent_interpretation"]
    assert agent["confidence_level"] == "moderate" and "nor rule it out" in agent["attribution_statement"]


def test_a_map_made_on_windows_is_explained_on_every_computer():
    """Its report names the model with backslashes; on a Mac the whole path was taken for the file name."""
    import json

    from app.services import upload_data
    from ml_engine.service import _files_run_dir
    from ml_engine.xai.surface_shap import _day

    run = _files_run_dir(upload_data.period_dir("2025-11-23"))
    assert "\\" in json.loads((run / "report.json").read_text())["pretrained_surface_model"]["source"]
    assert _day(run, "2025-11-23")[3].size
