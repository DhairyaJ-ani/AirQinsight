"""Cloudy cells and wind of the uploaded days: the model's estimate and ERA5, never a placeholder number."""

import numpy as np
import pytest
import xarray as xr
from rasterio.transform import from_origin

from app.services import upload_data

T = from_origin(72.77, 19.32, 0.035, 0.035)


@pytest.fixture
def run(tmp_path, monkeypatch):
    y, x = upload_data.cell_centres(T, (3, 2))
    dims, coords = ("time", "y", "x"), {"time": np.array(["2025-11-01"], "datetime64[ns]"), "y": y, "x": x}
    grid = np.arange(6, dtype="float32").reshape(1, 3, 2)
    xr.Dataset({"no2": (dims, grid + 100)}, coords).to_netcdf(tmp_path / "coarse_gapfilled.nc", engine="h5netcdf")
    xr.Dataset({"u10": (dims, grid), "v10": (dims, grid - 1)}, coords).to_netcdf(tmp_path / "coarse_raw.nc", engine="h5netcdf")
    monkeypatch.setattr("ml_engine.service._files_run_dir", lambda _: tmp_path)
    upload_data._stored_day.cache_clear()
    yield
    upload_data._stored_day.cache_clear()


def test_clouds_take_the_model_estimate_and_keep_observed_cells(run):
    arr = np.full((3, 2), np.nan, np.float32)
    arr[0, 0] = 7
    out = upload_data.fill_clouds(arr, T, "2025-11-01")
    assert out[0, 0] == 7 and out[2, 1] == 105 and not np.isnan(out).any()


def test_fully_cloudy_day_without_estimate_stays_empty(run):
    empty = np.full((3, 2), np.nan, np.float32)
    assert np.isnan(upload_data.fill_clouds(empty, T, "2025-12-25")).all()  # day not in the run
    assert np.isnan(upload_data.fill_clouds(empty, T, "2025-11-01", "pm25")).all()  # an NO2 estimate is no PM2.5


def test_wind_is_era5_or_absent(run):
    y, x = upload_data.cell_centres(T, (3, 2))
    u, v = upload_data.era5_wind("2025-11-01", y, x)
    assert u[2, 1] == 5 and v[2, 1] == 4
    assert upload_data.era5_wind("2025-12-25", y, x) is None


def test_a_stored_day_is_read_from_disk_once(run, monkeypatch):
    y, x = upload_data.cell_centres(T, (3, 2))
    first = upload_data.era5_wind("2025-11-01", y, x)
    first[0][:] = -1  # a caller's copy: changing it must not reach the next request
    monkeypatch.setattr(xr, "open_dataset", lambda *a, **k: pytest.fail("read again"))
    assert upload_data.era5_wind("2025-11-01", y, x)[0][2, 1] == 5


def test_research_files_do_not_work_out_the_mixing_heights_again(monkeypatch):
    from app.services import research_service, site_evidence

    research_service.data_file("Worli", "2026-12-05")
    before = site_evidence._mixing_height.cache_info().misses
    research_service.data_file("Worli", "2026-12-05")
    assert site_evidence._mixing_height.cache_info().misses == before
