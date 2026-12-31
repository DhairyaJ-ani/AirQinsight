"""Kriged gap filling, area-to-point sharpening, the plume between passes and loading LightGBM text models."""

import numpy as np
import pandas as pd
import pytest

from ml_engine.downscaling.area_kriging import area_to_point, sharpen
from ml_engine.grid import block_mean
from ml_engine.kriging import krige_gaps
from ml_engine.plume import day_frames, run_from, solver_for, wind_at

RNG = np.random.default_rng(0)


def smooth_field(days=12, h=12, w=10):
    y, x = np.mgrid[:h, :w]
    return np.stack([100 + 40 * np.sin((x + t) / 3) + 30 * np.cos(y / 3) for t in range(days)])


def test_kriging_keeps_observed_pixels_and_beats_the_mean_under_a_cloud():
    truth = smooth_field() + RNG.normal(0, 2, (12, 12, 10))
    cloudy = truth.copy()
    cloudy[5, 3:9, 2:8] = np.nan
    filled, error, _ = krige_gaps(cloudy)
    seen = np.isfinite(cloudy)
    np.testing.assert_allclose(filled[seen], cloudy[seen])
    hidden = ~seen
    rmse = np.sqrt(np.mean((filled[hidden] - truth[hidden]) ** 2))
    assert rmse < 0.6 * np.sqrt(np.mean((np.nanmean(cloudy[5]) - truth[hidden]) ** 2))
    assert (error[hidden] > 0).all()


def test_sharpened_map_keeps_every_satellite_pixel_and_no_negative_values():
    coarse, model = RNG.gamma(2, 20, (6, 5)), RNG.gamma(2, 20, (24, 20))
    fine = sharpen(coarse, model, 4, 0.15)
    np.testing.assert_allclose(block_mean(fine, 4), coarse, rtol=1e-6)
    assert fine.min() >= 0


def test_a_flat_map_stays_flat():
    np.testing.assert_allclose(area_to_point(np.full((5, 5), 42.0), 3), 42.0, rtol=1e-6)


def met(u=2.0, v=1.0, days=4):
    t = pd.date_range("2025-11-03", periods=24 * days, freq="h")
    return pd.DataFrame({"time_utc": t, "u10": np.broadcast_to(u, len(t)), "v10": np.broadcast_to(v, len(t))})


def test_plume_equals_the_satellite_at_every_pass():
    maps = {f"2025-11-0{d}": RNG.gamma(4, 25, (10, 8)) for d in (3, 4, 5)}
    frames = day_frames(maps, "2025-11-04", met(), 8.5, 1000, 1000)
    assert len(frames) == 48
    np.testing.assert_allclose(frames[17], maps["2025-11-04"])


def test_plume_is_steady_until_the_wind_turns_and_then_moves_with_it():
    y, x = np.mgrid[:31, :31]
    start = 20 + 100 * np.exp(-((x - 15) ** 2 + (y - 15) ** 2) / 8.0)
    solver, t0 = solver_for(start.shape, 1000, 1000), pd.Timestamp("2025-11-04 08:00")
    steady = run_from(solver, start, t0, 3, lambda t: (2.0, 0.0))[-1]
    np.testing.assert_allclose(steady, start, rtol=1e-6)
    # the wind turns to the north: rows count from north to south, so the plume grows at smaller rows
    turned = run_from(solver, start, t0, 3, lambda t: (0.0, 2.0) if t > t0 else (0.0, 0.0))[-1]
    assert turned[9, 15] > start[9, 15] + 5 and turned[21, 15] <= start[21, 15] + 1


def test_no_wind_is_invented_outside_the_stored_hours():
    with pytest.raises(LookupError):
        wind_at(met(), pd.Timestamp("2026-06-01"))


def test_lightgbm_text_model_with_windows_line_ends_loads(tmp_path):
    import lightgbm as lgb

    from ml_engine.lgbm_io import load_booster

    x = RNG.normal(size=(200, 3))
    model = lgb.train({"verbosity": -1}, lgb.Dataset(x, x[:, 0]), 5)
    path = tmp_path / "model.txt"
    path.write_bytes(model.model_to_string().replace("\n", "\r\n").encode())
    np.testing.assert_allclose(load_booster(path).predict(x), model.predict(x))
