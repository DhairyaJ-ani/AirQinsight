import numpy as np
import pandas as pd

from ml_engine.forecasting.station_convlstm import HORIZONS_H, forecast
from ml_engine.forecasting.station_trees import StationTrees, load, save, usual_hours

LATEST = pd.Timestamp("2026-12-30 16:00")
STATIONS = pd.DataFrame({"name": [f"S{i}" for i in range(12)], "lat": 19 + np.arange(12) / 60, "lon": 72.8 + np.arange(12) / 60,
                         "mean": 30.0}, index=pd.Index(range(12), name="sensor_id"))


class Rise:
    """Always 4 ug/m3 above the latest reading."""

    def predict(self, x):
        return np.full(len(x), 4.0)


def readings(hours):
    index = pd.date_range(end=LATEST, periods=hours, freq="h")
    return pd.DataFrame(np.random.default_rng(1).uniform(10, 60, (hours, 12)), index=index, columns=range(12))


def test_forecast_adds_the_change_and_skips_silent_stations():
    data = readings(48)
    data.iloc[-1, 0] = np.nan
    data[5] = data[5].where(data.index == LATEST)  # back after a day of silence: still gets a forecast
    out = forecast(StationTrees(STATIONS, [(Rise(), Rise())] * len(HORIZONS_H)), {"model": "XGBoost + LightGBM"}, data)
    assert out["model"] == "XGBoost + LightGBM"
    assert [s["sensor_id"] for s in out["stations"]] == list(range(1, 12))
    for s in out["stations"]:
        assert all(abs(h["value"] - s["value"] - 4) < 0.11 for h in s["horizons"])


def test_only_the_last_week_reaches_the_features():
    n = StationTrees.history_h
    model, data = StationTrees(STATIONS), readings(n + 10).to_numpy(np.float32)
    changed, hours, at = data.copy(), np.arange(n + 10) % 24, np.array([n])
    changed[n + 1:] = 500  # the future
    changed[0] = 500  # older than a week: live forecasts do not have it
    for h in HORIZONS_H:
        np.testing.assert_array_equal(model._features(data, hours, at, h), model._features(changed, hours, at, h))
        row = data[1:n + 1]  # the live window gives the same features as the training history
        np.testing.assert_allclose(model._features(data, hours, at, h), model._features(row, hours[1:n + 1], np.array([n - 1]), h))


def test_range_contains_the_forecast_and_saved_models_give_the_same_values(tmp_path):
    import lightgbm as lgb
    import xgboost as xgb

    data = readings(400)
    values, hours, at = data.to_numpy(np.float32), data.index.hour.to_numpy(), np.arange(200, 390)
    model = StationTrees(STATIONS, hourly=usual_hours(values, hours))
    for h in HORIZONS_H:
        x, y = model._features(values, hours, at, h).reshape(len(at) * 12, -1), (values[at + h % 6] - values[at]).ravel()
        model.models.append((xgb.XGBRegressor(n_estimators=5).fit(x, y), lgb.LGBMRegressor(n_estimators=5, verbose=-1).fit(x, y)))
    save(model, {"spread": [0.3] * 4}, tmp_path / "m.joblib")
    loaded, info = load(tmp_path / "m.joblib")
    np.testing.assert_allclose(loaded.predict(values, hours, at), model.predict(values, hours, at), rtol=1e-5)
    for s in forecast(loaded, info, data)["stations"]:
        assert all(h["low"] <= h["value"] <= h["high"] for h in s["horizons"])
