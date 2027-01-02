"""The upload page's processing and the home map's layers."""

import numpy as np
import pytest

from app.services import upload_data

URL = "/api/v1/downscale"
has_run = pytest.mark.skipif(upload_data.fine_day("2025-11-05") is None, reason="needs the stored model run")


async def _post(client, content, name, **params):
    return await client.post(f"{URL}/process", params=params, files={"file": (name, content, "image/tiff")})


@has_run
@pytest.mark.asyncio
async def test_a_bundled_day_gets_the_models_map(admin_client):
    path = next(upload_data.data_dir().glob("*2025-11-05.tif"))
    out = (await _post(admin_client, path.read_bytes(), path.name)).json()
    assert out["method"] == "model" and out["cloud_percent"] == 16.9 and out["scores"]["downscaler_r2"] == 0.93
    assert (out["fine"]["width"], out["fine"]["height"]) == (140, 182) and None not in out["filled"]["values"]
    tif = await _post(admin_client, path.read_bytes(), path.name, output="tif")
    assert tif.content[:2] in (b"II", b"MM")


@pytest.mark.asyncio
async def test_another_file_gets_a_simple_fill_and_no_scores(admin_client):
    arr = np.array([[1, np.nan], [3, 4]], dtype=np.float32)
    out = (await _post(admin_client, upload_data.as_tif(arr, upload_data.rasterio.Affine(1, 0, 0, 0, -1, 0)), "2025-11-05.tif")).json()
    assert out["raw"]["values"] == [1, None, 3, 4] and None not in out["filled"]["values"]
    assert out["method"] == "neighbours" and out["fine"] is None and out["scores"] is None and out["cloud_percent"] == 25


@pytest.mark.asyncio
async def test_unreadable_and_fully_cloudy_files(admin_client):
    assert (await _post(admin_client, b"no raster", "a.tif")).status_code == 422
    clouds = upload_data.as_tif(np.full((2, 2), np.nan), upload_data.rasterio.Affine(1, 0, 0, 0, -1, 0))
    assert (await _post(admin_client, clouds, "a.tif")).json()["filled"] is None
    assert (await _post(admin_client, clouds, "a.tif", output="tif")).status_code == 422


@has_run
@pytest.mark.asyncio
async def test_map_layers(admin_client):
    raw, _ = upload_data.layer("2025-11-05", "no2", "raw")
    filled, _ = upload_data.layer("2025-11-05", "no2", "filled")
    fine, t = upload_data.layer("2025-11-05", "no2", "fine")
    assert np.isnan(raw).any() and not np.isnan(filled).any() and round(t.a, 4) == 0.0025 and round(t.c, 2) == 72.77
    assert abs(fine.mean() - filled.mean()) < 5  # the fine map keeps the coarse level
    assert (await admin_client.get(f"{URL}/layer", params={"date": "2025-11-05", "kind": "fine"})).status_code == 200
    assert (await admin_client.get(f"{URL}/layer", params={"date": "2025-11-05", "kind": "fine", "pollutant": "co"})).status_code == 404


@pytest.mark.asyncio
async def test_the_app_opens_on_a_mostly_clear_day(admin_client):
    out = (await admin_client.get(f"{URL}/dates")).json()
    assert upload_data.cloudy("no2", out["default_date"]).mean() <= 0.5 and out["preliminary"] == []
