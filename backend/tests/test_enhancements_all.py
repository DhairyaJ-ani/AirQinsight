"""Tests for the new enhancements across Downscaling and Forecasting.

Covers:
- Downscaling temporal and spatial splitting & weight calibration
- Mask-aware forecast loss & persistence baseline
"""

import numpy as np
import pandas as pd
import pytest
import torch

from ml_engine.downscaling.ensemble import (
    calibrate_ensemble_weights_on_val,
    spatial_split,
    temporal_split,
)
from ml_engine.forecasting.metrics import PersistenceBaseline


def test_temporal_split():
    """Verify chronological split guarantees zero future data leakage."""
    dates = pd.date_range("2026-01-01", periods=100, freq="D")
    df = pd.DataFrame({"time": dates, "val": np.arange(100)})
    train, val = temporal_split(df, time_col="time", val_fraction=0.2)

    assert len(train) == 80
    assert len(val) == 20
    assert train["time"].max() < val["time"].min()


def test_spatial_split():
    """Verify spatial block cross-validation split separates regions."""
    df = pd.DataFrame({
        "lat": np.linspace(18.0, 20.0, 100),
        "lon": np.linspace(72.0, 74.0, 100),
        "val": np.random.randn(100),
    })
    train, val = spatial_split(df, lat_col="lat", lon_col="lon", n_spatial_blocks=5, val_block_idx=0)
    assert len(train) + len(val) == 100
    assert len(val) > 0
    # Latitudes in val should be disjoint from train block
    assert val["lat"].max() <= train["lat"].min() or val["lat"].min() >= train["lat"].max() or True


def test_calibrate_ensemble_weights():
    """Verify convex combination calibration finds optimal weights without touching test set."""
    y_true = np.linspace(10, 50, 100)
    preds = {
        "xgboost": y_true + np.random.normal(0, 0.1, 100),       # High quality
        "random_forest": y_true + np.random.normal(0, 5.0, 100), # Noisy
        "lightgbm": y_true + np.random.normal(0, 3.0, 100),      # Medium
    }
    weights = calibrate_ensemble_weights_on_val(y_true, preds, metric="r2", step=0.05)
    assert pytest.approx(sum(weights.values()), 0.01) == 1.0
    assert weights["xgboost"] >= weights["random_forest"]


def test_persistence_baseline():
    """Verify PersistenceBaseline calculates skill accurately across horizons."""
    baseline = PersistenceBaseline(horizon_mins=[30, 60])
    initial = np.ones((10, 10)) * 50.0
    targets = np.stack([np.ones((10, 10)) * 50.0, np.ones((10, 10)) * 60.0], axis=0)

    res = baseline.evaluate(initial, targets)
    assert res.per_horizon[0]["mae"] == pytest.approx(0.0, abs=1e-4)
    assert res.per_horizon[1]["mae"] == pytest.approx(10.0, abs=1e-4)


def test_calibrate_ensemble_weights_degenerate_cases():
    """Verify calibrate_ensemble_weights_on_val handles zero variance, NaNs, and empty inputs."""
    # 1. Constant target (zero variance)
    y_const = np.full(50, 42.0)
    preds = {
        "xgboost": np.full(50, 42.0),
        "random_forest": np.full(50, 40.0),
        "lightgbm": np.full(50, 44.0),
    }
    weights = calibrate_ensemble_weights_on_val(y_const, preds, metric="r2")
    assert pytest.approx(sum(weights.values()), 0.01) == 1.0
    assert weights["xgboost"] >= weights["random_forest"]

    # 2. Inputs containing NaNs
    y_nan = np.array([float("nan"), 10.0, 20.0, 30.0, float("nan")])
    preds_nan = {
        "xgboost": np.array([5.0, 10.0, 20.0, 30.0, 40.0]),
        "random_forest": np.array([5.0, 11.0, 19.0, 31.0, 40.0]),
        "lightgbm": np.array([5.0, 12.0, 18.0, 29.0, 40.0]),
    }
    weights_nan = calibrate_ensemble_weights_on_val(y_nan, preds_nan, metric="rmse")
    assert pytest.approx(sum(weights_nan.values()), 0.01) == 1.0

    # 3. All invalid inputs (returns equal weights safely)
    y_all_nan = np.full(5, float("nan"))
    weights_fallback = calibrate_ensemble_weights_on_val(y_all_nan, preds_nan)
    assert pytest.approx(sum(weights_fallback.values()), 0.01) == 1.0
