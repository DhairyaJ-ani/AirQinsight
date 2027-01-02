"""The simulator starts from the stored ground-level map (gap-filled on cloudy days), or reports no data."""

import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from app.dependencies import get_current_user
from app.main import app
from ml_engine import service

BBOX = "72.8,19.0,72.9,19.1"
CLEAR, CLOUDY = "2025-11-05", "2025-11-01"


@pytest.fixture(autouse=True)
def stored_run(tmp_path, monkeypatch):
    run = tmp_path / "files_test"
    run.mkdir()
    times = pd.to_datetime([CLOUDY, CLEAR])
    column = np.full((2, 2, 2), 150.0, np.float32)  # µmol/m²: must never reach the result
    column[0] = np.nan
    surface = np.full((2, 40, 40), 30.0, np.float32)
    surface[:, 10, 10] = 61.0
    surface[:, :20, 30:] = 4.0  # clean sea air, below the simulator's background level
    xr.Dataset({"no2": (("time", "y", "x"), column)}, {"time": times}).to_netcdf(run / "coarse_raw.nc", engine="h5netcdf")
    xr.Dataset({"no2_surface": (("time", "y", "x"), surface)}, {"time": times}).to_netcdf(
        run / "no2_surface_fine.nc", engine="h5netcdf")
    people = np.full((40, 40), 100.0, np.float32)  # residents per 100 m cell
    people[:, 30:] = -200.0  # open sea
    xr.Dataset({"population": (("y", "x"), people)}).to_netcdf(run / "static_fine.nc", engine="h5netcdf")
    (run / "report.json").write_text(json.dumps({
        "config": {"bbox": [72.8, 19.0, 72.9, 19.1], "start_date": CLOUDY, "end_date": CLEAR},
        "grids": {"fine": {"west": 72.8, "north": 19.1, "res": 0.0025, "width": 40, "height": 40, "crs": "EPSG:4326"}}}))
    monkeypatch.setattr(service, "RUNS_ROOT", tmp_path)
    app.dependency_overrides[get_current_user] = lambda: {"id": "u"}
    yield
    app.dependency_overrides.pop(get_current_user, None)


async def _run(client, **body):
    res = await client.post("/api/v1/simulator/run", json={"bbox": BBOX, **body})
    assert res.status_code == 200
    return res.json()


@pytest.mark.asyncio
async def test_uses_ground_level_map(client):
    out = await _run(client, observation_date=CLEAR)
    assert out["impact"]["baseline_peak_no2"] == 61.0  # the ground-level peak, at full resolution
    assert out["grid_shape"] == [40, 40] and out["baseline_grid"][10][10] == 61.0
    assert out["estimated"] is False
    assert out["simulated_grid"] == out["baseline_grid"]  # no lever moved: nothing changes
    assert not {"xai", "hotspots", "policy_recommendations"} & out.keys()  # nothing computed backs them
    assert out["bounds"] == pytest.approx([72.8, 19.0, 72.9, 19.1])


@pytest.mark.asyncio
async def test_cloudy_day_uses_labelled_estimate(client):
    out = await _run(client, observation_date=CLOUDY)
    assert out["status"] == "success" and out["estimated"] is True
    assert out["impact"]["baseline_peak_no2"] == 61.0


@pytest.mark.asyncio
async def test_exposure_counts_residents_not_cells(client, tmp_path):
    impact = (await _run(client, observation_date=CLEAR))["impact"]
    # 40 x 30 land cells above 25 µg/m³, about 263 x 277 m each, 100 people per hectare; no one at sea
    assert impact["baseline_who_exposed_pop"] == pytest.approx(1200 * 263 * 277 / 1e4 * 100, rel=0.01)
    assert impact["baseline_exposed_pop"] == 0

    (tmp_path / "files_test" / "static_fine.nc").unlink()
    from app.services import simulator_service

    simulator_service._load_surface_map.cache_clear()
    impact = (await _run(client, observation_date=CLEAR))["impact"]
    assert impact["baseline_who_exposed_pop"] is None  # no population map: no guess


@pytest.mark.asyncio
async def test_chat_simulates_the_same_map(client):
    from app.agent.mission_controller import _simulator_card
    from app.agent.parser import rule_based_parse
    from app.agent.specialists import simulator_agent

    for question in ("What if we cut traffic in Mumbai?", "What if we shut industrial plants in Mumbai?"):
        assert rule_based_parse(question)["intent"] == "analysis"  # understood without the LLM
    state = {"user_query": "what if we cut traffic", "bbox": BBOX, "observation_date": CLEAR, "location": "Mumbai"}
    card = _simulator_card((await simulator_agent(state))["simulator_result"])
    assert card["impact"]["baseline_peak_no2"] == 61.0 and card["impact"]["simulated_peak_no2"] < 61.0
    assert card["request"]["traffic_emission_factor"] == 0.6
    assert (await _run(client, **card["request"]))["impact"] == card["impact"]  # what the card's button calls

    # no map, no day, or another pollutant: no card rather than a made-up plume
    for change in ({"observation_date": "2024-01-01"}, {"observation_date": None}, {"pollutant": "pm25"}):
        assert _simulator_card((await simulator_agent({**state, **change}))["simulator_result"]) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("body, reason", [
    ({"observation_date": "2024-01-01"}, "No ground-level"),
    ({"observation_date": CLEAR, "bbox": "77.2,28.5,77.3,28.7"}, "No ground-level"),  # Delhi: not the Mumbai map
    ({"observation_date": "not-a-date"}, "Invalid date"),
])
async def test_no_data_instead_of_invented_values(client, body, reason):
    out = await _run(client, **body)
    assert out["status"] == "no_data" and reason in out["message"]
    assert "impact" not in out and "baseline_grid" not in out


def test_the_cut_the_user_names_is_the_one_simulated():
    from app.agent.specialists import asked_cut

    assert asked_cut("what if we cut truck traffic by 30%?").traffic_emission_factor == 0.7
    assert asked_cut("industrial emissions increase 20 percent").industrial_emission_factor == 1.2
    assert asked_cut("what if it rains") is None


@pytest.mark.parametrize("question,traffic,industry,name", [
    ("what if we cut traffic by 30% and industry by 20%", 0.7, 0.8, "-30% traffic, -20% industrial"),
    ("30% fewer trucks and 20% less industry", 0.7, 0.8, "-30% traffic, -20% industrial"),
    ("cut traffic and industry by 30%", 0.7, 0.7, "-30% traffic, industrial"),
    ("30% less traffic and industry", 0.7, 0.7, "-30% traffic, industrial"),
    ("traffic grows by 10% but industry is cut by 40%", 1.1, 0.6, "+10% traffic, -40% industrial"),
    ("यातायात 30% कम और उद्योग 20% कम", 0.7, 0.8, "-30% traffic, -20% industrial"),
    ("cut traffic by 30% but not industry", 0.7, 1.0, "-30% traffic"),
    ("cut traffic by 30% not industry", 0.7, 1.0, "-30% traffic"),
    ("keep industry the same and cut traffic by 40%", 0.6, 1.0, "-40% traffic"),
    ("cut traffic by 40% keeping industry the same", 0.6, 1.0, "-40% traffic"),
    ("we don't touch industry and cut traffic by 40%", 0.6, 1.0, "-40% traffic"),
    ("cut not only traffic but also industry by 20%", 0.8, 0.8, "-20% traffic, industrial"),
    ("reduce traffic by 30% or industry by 20%", 0.7, 0.8, "-30% traffic, -20% industrial"),
    ("यातायात 30% कम लेकिन उद्योग नहीं", 0.7, 1.0, "-30% traffic"),
])
def test_each_percentage_belongs_to_its_own_sector(question, traffic, industry, name):
    from app.agent.specialists import asked_cut

    cut = asked_cut(question)
    assert (cut.traffic_emission_factor, cut.industrial_emission_factor, cut.name) == (traffic, industry, name)


@pytest.mark.parametrize("question,unclear", [
    ("increase buses so traffic drops 15%", True), ("reduce traffic from 100% to 70%", True), ("cut traffic to 70%", True),
    ("cut traffic by 30% and increase industry by 10%", False), ("what if traffic is 100% banned", False), ("cut traffic by 30%", False),
])
def test_a_cut_that_can_be_read_two_ways_is_asked_about(question, unclear):
    from app.agent.specialists import cut_unclear

    assert cut_unclear(question) == unclear


def test_the_wind_is_era5_or_still():
    import numpy as np

    from app.services import upload_data

    u, v = upload_data.day_wind("1999-01-01", np.array([19.0, 19.1]), np.array([72.8, 72.9, 73.0]))
    assert u.shape == (2, 3) and not u.any() and not v.any()
