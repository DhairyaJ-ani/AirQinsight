import json

import numpy as np
import pandas as pd
import pytest

from ml_engine.forecasting import station_days
from ml_engine.forecasting.station_convlstm import forecast
from ml_engine.forecasting.station_trees import WEEK_H, ReadingsOnly, load

LATEST = pd.Timestamp("2026-12-30 16:00")


def live(city, pollutant, hours=WEEK_H + 30):
    """Made-up readings of the real stations, and the answer the days are added to."""
    model, _ = load(station_days.model_path(city, pollutant), station_days.StationDays)
    data = pd.DataFrame(np.random.default_rng(1).uniform(20, 60, (hours, len(model.stations))),
                        index=pd.date_range(end=LATEST, periods=hours, freq="h"), columns=model.stations.index)
    return data, lambda d: forecast(ReadingsOnly(model.stations), {"model": "CPCB readings"}, d)


@pytest.mark.parametrize("pollutant, days", [("no2", 3), ("pm25", 1)])
def test_each_pollutant_gets_only_the_days_that_passed_the_test(pollutant, days):
    data, answer = live("mumbai", pollutant)
    out = station_days.add_days(answer(data), data, "mumbai", pollutant)
    json.dumps(out)
    for s in out["stations"]:
        assert [d["day"] for d in s["days"]] == list(range(1, days + 1))
        assert [pd.Timestamp(d["to"]) for d in s["days"]] == [LATEST + pd.Timedelta(days=k) for k in range(1, days + 1)]
        assert all(0 <= d["low"] <= d["value"] <= d["high"] for d in s["days"])
    scores = out["days_accuracy"]
    assert len(scores["rmse"]) == days
    assert all(ours < min(a, b) for ours, a, b in zip(scores["rmse"], scores["rmse_last_day"], scores["rmse_last_week"]))


def test_a_station_with_too_few_readings_gets_no_days():
    data, answer = live("mumbai", "no2")
    data.iloc[-24:-7, 0] = np.nan  # back for 7 hours after an outage
    silent, other = station_days.add_days(answer(data), data, "mumbai", "no2")["stations"][:2]
    assert (silent["days"], silent["day_readings"]) == ([], 7)
    assert len(other["days"]) == 3 and other["day_readings"] == 24


def test_an_outage_of_the_whole_feed_gives_no_days_and_no_error():
    data, answer = live("mumbai", "pm25")
    data.iloc[-60:-5] = np.nan
    assert all(s["days"] == [] for s in station_days.add_days(answer(data), data, "mumbai", "pm25")["stations"])


def test_only_the_last_week_reaches_the_days():
    data, _ = live("mumbai", "no2")
    model, _ = load(station_days.model_path("mumbai", "no2"), station_days.StationDays)
    values, at = data.to_numpy(np.float32), len(data) - 11
    changed = values.copy()
    changed[at + 1:] = 500  # the future
    changed[:at - WEEK_H] = 500  # live forecasts do not have it
    window = slice(at - WEEK_H, at + 1)
    full = model.predict_days(values, data.index, np.array([at]))
    np.testing.assert_allclose(full, model.predict_days(changed, data.index, np.array([at])), atol=0.05)
    np.testing.assert_allclose(full, model.predict_days(values[window], data.index[window], np.array([WEEK_H])), atol=0.05)


def test_a_city_without_a_model_keeps_its_answer():
    answer = {"latest_reading": LATEST.isoformat(), "stations": []}
    assert station_days.add_days(answer, pd.DataFrame(), "delhi", "no2") is answer
