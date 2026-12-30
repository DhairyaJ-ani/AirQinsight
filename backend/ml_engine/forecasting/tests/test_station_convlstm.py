import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from ml_engine.forecasting.station_convlstm import HISTORY_H, HORIZONS_H, StationForecaster, forecast  # noqa: E402

LATEST = pd.Timestamp("2026-12-30 16:00")


@pytest.fixture
def model():
    rng = np.random.default_rng(0)
    stations = pd.DataFrame({"name": [f"S{i}" for i in range(12)], "lat": 19 + rng.random(12) / 5, "lon": 72.8 + rng.random(12) / 5,
                             "mean": 30.0}, index=pd.Index(range(12), name="sensor_id"))
    m = StationForecaster(stations)
    m.coef, m.nets = m._t(np.zeros((len(HORIZONS_H), 21))), [None]  # no regression, no network: the reading stays
    return m


def readings(hours=48):
    index = pd.date_range(end=LATEST, periods=hours, freq="h")
    return pd.DataFrame(np.random.default_rng(1).uniform(10, 60, (hours, 12)), index=index, columns=range(12))


def test_forecast_starts_from_the_latest_hour_with_enough_stations(model):
    data = readings()
    data.iloc[-1, 3:] = np.nan  # only 3 stations reported the last hour
    data.iloc[-2, 0] = np.nan
    out = forecast(model, {}, data)
    assert pd.Timestamp(out["latest_reading"]) == LATEST - pd.Timedelta(hours=1)
    assert [s["sensor_id"] for s in out["stations"]] == list(range(1, 12))  # a silent station gets no forecast
    first = out["stations"][0]
    assert [h["hours"] for h in first["horizons"]] == list(HORIZONS_H)
    assert first["value"] == round(data.iloc[-2, 1], 1)
    # stations sharing a 1 km cell or its neighbours blend a little; the rest keep their own reading
    assert np.median([abs(s["horizons"][0]["value"] - s["value"]) for s in out["stations"]]) < 3


def test_future_readings_never_reach_the_forecast(model):
    data = readings(HISTORY_H + 10).to_numpy(np.float32)
    at = np.array([HISTORY_H])
    changed = data.copy()
    changed[HISTORY_H + 1:] = 500
    hours = np.arange(len(data)) % 24
    for a, b in zip(model._inputs(data, hours, at), model._inputs(changed, hours, at)):
        np.testing.assert_array_equal(a.numpy(), b.numpy())


def test_no_live_data_is_reported(model):
    with pytest.raises(LookupError):
        forecast(model, {}, readings() * np.nan)


def test_stations_fetched_together_keep_their_own_readings(monkeypatch):
    import time

    import pandas as pd

    from ml_engine.forecasting.station_convlstm import fetch_recent
    from ml_engine.ingestion import openaq

    def fetch(client, sensor_id, start, end):
        time.sleep(0.02 * (3 - sensor_id))  # the first station answers last
        return pd.DataFrame({"date": ["2026-12-30 10:00"], "no2": [10.0 * sensor_id]})

    monkeypatch.setattr(openaq, "_load_key", lambda: "test")
    monkeypatch.setattr(openaq, "_fetch_hours_range", fetch)
    recent = fetch_recent([1, 2, 3], pd.Timestamp("2026-12-30 12:00"))
    assert recent.loc["2026-12-30 11:00"].to_dict() == {1: 10.0, 2: 20.0, 3: 30.0}
