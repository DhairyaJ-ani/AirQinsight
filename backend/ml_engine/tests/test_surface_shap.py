"""SHAP drivers: additive, from the model that made the stored map, and refused for any other map."""

import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ml_engine.config import PRETRAINED_SURFACE_MODEL
from ml_engine.grid import GridSpec
from ml_engine.report.pdf import build_simulation_report_pdf
from ml_engine.surface import SurfaceFeatureBuilder, SurfaceModel
from ml_engine.xai.surface_shap import explain_hotspots, summary

DAY, FACTOR = "2025-11-02", 8


@pytest.fixture
def run(tmp_path):
    """A stored run with random inputs, mapped by the shipped ground-level model."""
    rng = np.random.default_rng(0)
    times = pd.date_range("2025-11-01", periods=2)
    fine = GridSpec(west=72.8, north=19.1, res=0.0025, width=4 * FACTOR, height=4 * FACTOR)
    met = {"blh": 800, "u10": 2, "v10": 1, "t2m": 300, "sp": 1e5, "co": 40, "ssrd": 600, "tp": 0.1, "sshf": 100}
    noise = lambda level, *shape: (level * rng.uniform(0.7, 1.3, shape)).astype(np.float32)  # noqa: E731
    coarse = xr.Dataset({k: (("time", "y", "x"), noise(v, 2, 4, 4)) for k, v in {**met, "no2": 120}.items()}, {"time": times})
    static = xr.Dataset({k: (("y", "x"), noise(v, *fine.shape)) for k, v in {
        "elevation": 20, "night_lights": 30, "ghsl_built": 2000, "population": 200, "road_density": 5, "power_plants": 2,
    }.items()})
    filled = xr.Dataset({"no2": coarse["no2"], "fill_flag": (("time", "y", "x"), np.zeros((2, 4, 4), np.uint8))})
    column = xr.Dataset({"no2_column_fine": (("time", "y", "x"), noise(120, 2, *fine.shape))}, {"time": times})
    builder = SurfaceFeatureBuilder(static, coarse, filled["no2"], column["no2_column_fine"], FACTOR, filled["fill_flag"])
    surface = (builder.predict_map(SurfaceModel.load(PRETRAINED_SURFACE_MODEL)) * 0.675).to_dataset(name="no2_surface")
    for name, ds in {"coarse_raw": coarse, "static_fine": static, "coarse_gapfilled": filled, "no2_column_fine": column,
                     "no2_surface_fine": surface}.items():
        ds.to_netcdf(tmp_path / f"{name}.nc", engine="h5netcdf")
    (tmp_path / "report.json").write_text(json.dumps({
        "config": {"refine_factor": FACTOR},
        "pretrained_surface_model": {"source": str(PRETRAINED_SURFACE_MODEL), "calibration": {"factor": 0.675}},
        "grids": {"fine": {"west": 72.8, "north": 19.1, "res": 0.0025, "width": 4 * FACTOR, "height": 4 * FACTOR}}}))
    return tmp_path


def test_drivers_add_up_to_the_stored_map(run):
    out = explain_hotspots(run, DAY)
    surface = xr.load_dataset(run / "no2_surface_fine.nc", engine="h5netcdf")["no2_surface"].sel(time=DAY).values
    assert out["hotspots"]
    for h in out["hotspots"]:
        assert h["value"] == pytest.approx(surface[tuple(h["cell"])], abs=0.06)
        assert out["base_value"] + sum(d["shap"] for d in h["drivers"]) == pytest.approx(h["value"], abs=0.2)
        assert sum(d["percentage"] for d in h["drivers"]) == pytest.approx(100, abs=1)
        assert h["near"] in summary(h, out["base_value"])


def test_explains_the_places_the_user_adds(run):
    out = explain_hotspots(run, DAY, points=((10.0, 10.0), (19.0512, 72.8312)))  # the first is outside the map
    surface = xr.load_dataset(run / "no2_surface_fine.nc", engine="h5netcdf")["no2_surface"].sel(time=DAY).values
    [added] = [h for h in out["hotspots"] if h["point"] is not None]
    assert added is out["hotspots"][-1] and added["point"] == 1 and added["rank"] == len(out["hotspots"])
    assert added["cell"] == [19, 12]
    assert added["value"] == pytest.approx(surface[19, 12], abs=0.06)
    assert out["base_value"] + sum(d["shap"] for d in added["drivers"]) == pytest.approx(added["value"], abs=0.2)


def test_refuses_a_map_this_model_did_not_make(run):
    path = run / "no2_surface_fine.nc"
    changed = xr.load_dataset(path, engine="h5netcdf") + 5
    path.unlink()
    changed.to_netcdf(path, engine="h5netcdf")
    with pytest.raises(LookupError, match="another version"):
        explain_hotspots(run, DAY)
    (run / "report.json").write_text(json.dumps({"config": {}}))
    with pytest.raises(LookupError, match="pre-trained"):
        explain_hotspots(run, DAY)


def test_simulation_pdf_prints_the_drivers_it_is_given(run):
    import io

    import pdfplumber

    drivers = {"base_value": 30.0, "hotspots": [{"near": "Chembur <b>", "value": 45.0, "drivers": [
        {"key": "roads", "shap": 18.0}, {"key": "wind", "shap": -3.0}]}]}
    with pdfplumber.open(io.BytesIO(build_simulation_report_pdf({"impact": {}, "drivers": drivers}))) as pdf:
        text = "\n".join(p.extract_text() for p in pdf.pages)
    assert "Road density: +18.0" in text and "Wind: -3.0" in text and "Chembur <b>" in text
    with pdfplumber.open(io.BytesIO(build_simulation_report_pdf({"impact": {}}))) as pdf:
        assert "Road density" not in "\n".join(p.extract_text() for p in pdf.pages)
