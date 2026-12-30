import numpy as np
import pandas as pd

from ml_engine.forecasting.station_convlstm import HISTORY_H, HORIZONS_H, forecast
from ml_engine.forecasting.station_trees import StationTrees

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


def test_only_the_last_24_hours_reach_the_features():
    model, data = StationTrees(STATIONS), readings(HISTORY_H + 10).to_numpy(np.float32)
    changed, hours, at = data.copy(), np.arange(HISTORY_H + 10) % 24, np.array([HISTORY_H])
    changed[HISTORY_H + 1:] = 500  # the future
    changed[0] = 500  # 24 h old: live forecasts do not have it
    for h in HORIZONS_H:
        np.testing.assert_array_equal(model._features(data, hours, at, h), model._features(changed, hours, at, h))
        row = data[1:HISTORY_H + 1]  # the live window gives the same features as the training history
        np.testing.assert_allclose(model._features(data, hours, at, h), model._features(row, hours[1:HISTORY_H + 1], np.array([HISTORY_H - 1]), h))
