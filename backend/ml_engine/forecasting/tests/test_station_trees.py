import http.client

import numpy as np
import pandas as pd
import pytest

from ml_engine.forecasting.station_convlstm import HISTORY_H, forecast, load_history
from ml_engine.forecasting.station_trees import HORIZONS_H, QUICK_H, ReadingsOnly, StationTrees, load, quarters_of, save, usual_hours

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
    assert out["stations"][0]["recent"][-1] == out["stations"][0]["value"] and len(out["stations"][0]["recent"]) == HISTORY_H
    for s in out["stations"]:
        assert [h["hours"] for h in s["horizons"]] == list(HORIZONS_H)
        assert all(abs(h["value"] - s["value"] - 4) < 0.11 for h in s["horizons"])


def test_only_the_last_week_reaches_the_features():
    model = StationTrees(STATIONS)
    n = model.history_h
    data = readings(n + 10).to_numpy(np.float32)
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
    save(model, {"spread": [0.3] * len(HORIZONS_H)}, tmp_path / "m.joblib")
    loaded, info = load(tmp_path / "m.joblib")
    np.testing.assert_allclose(loaded.predict(values, hours, at), model.predict(values, hours, at), rtol=1e-5)
    for s in forecast(loaded, info, data)["stations"]:
        assert all(h["low"] <= h["value"] <= h["high"] for h in s["horizons"])


def test_a_pollutant_without_a_model_has_readings_only():
    out = forecast(ReadingsOnly(STATIONS), {"model": "CPCB readings"}, readings(48))
    assert len(out["stations"]) == 12 and out["stations"][0]["horizons"] == []


def test_history_of_another_pollutant_drops_stuck_monitor_values(tmp_path):
    folder = tmp_path / "openaq_pm25"
    folder.mkdir()
    pd.DataFrame({"sensor_id": [1, 2], "name": ["A", "B"], "lat": 19.0, "lon": 72.8}).to_csv(folder / "sensors.csv", index=False)
    values = 60 + 30 * np.sin(np.arange(2400) / 40) + np.random.default_rng(0).normal(0, 3, 2400)
    values[100] = 985
    for sid in (1, 2):
        pd.DataFrame({"date": pd.date_range("2026-01-01", periods=2400, freq="h"), "pm25": values + sid}).to_csv(folder / f"sensor_{sid}_a.csv.gz", index=False)
    data, stations = load_history(tmp_path, "pm25", 984)
    assert list(stations.index) == [1, 2] and np.isnan(data.iloc[100]).all() and 40 < stations["mean"].min() < 80


def test_the_no2_history_is_downloaded_to_the_folder_that_training_reads(monkeypatch):
    from ml_engine.forecasting import station_history, station_trees

    asked = []
    monkeypatch.setattr(station_history, "download", lambda *a: asked.append(a))
    station_trees.download("mumbai", "no2", pd.Timestamp("2027-01-01 12:00"))
    assert asked == [("mumbai", "2025-02-01", "2026-12-31")]


def test_the_next_hours_use_the_quarters_and_the_later_ones_stay_as_they_were(tmp_path):
    import lightgbm as lgb
    import xgboost as xgb

    data, times = readings(400), pd.date_range(end=LATEST + pd.Timedelta(minutes=45), periods=1603, freq="15min")
    fine = pd.DataFrame(np.random.default_rng(2).uniform(10, 60, (len(times), 12)), index=times, columns=range(12))
    parts = quarters_of(fine, data.index, data.columns)
    assert parts.shape == (401, 4, 12) and parts[-2, 3, 0] == np.float32(fine.loc[LATEST, 0])
    assert parts[-1, 2, 0] == np.float32(fine.iloc[-1, 0]) and np.isnan(parts[-1, 3]).all()  # the hour that is still running

    values, hours, at = data.to_numpy(np.float32), data.index.hour.to_numpy(), np.arange(200, 390)
    model = StationTrees(STATIONS, hourly=usual_hours(values, hours))
    fit = lambda x, y: (xgb.XGBRegressor(n_estimators=5).fit(x, y), lgb.LGBMRegressor(n_estimators=5, verbose=-1).fit(x, y))  # noqa: E731
    for h in HORIZONS_H:
        x, y = model._features(values, hours, at, h), (values[at + h % 6] - values[at]).ravel()
        model.models.append(fit(x.reshape(len(y), -1), y))
        if h in QUICK_H:
            model.quick.append(fit(np.concatenate([x, model._quarter_features(values, parts, at)], -1).reshape(len(y), -1), y))
    save(model, {}, tmp_path / "m.joblib")
    loaded = load(tmp_path / "m.joblib")[0]
    plain, quick = loaded.predict(values, hours, at), loaded.predict(values, hours, at, parts)
    np.testing.assert_allclose(quick, model.predict(values, hours, at, parts), rtol=1e-5)
    assert np.array_equal(plain[:, 3:], quick[:, 3:]) and not np.allclose(plain[:, :3], quick[:, :3])
    out = forecast(loaded, {}, data, quarters=lambda window: quarters_of(fine, window, STATIONS.index))
    np.testing.assert_allclose([s["horizons"][0]["value"] for s in out["stations"]], loaded.predict(values, hours, np.array([399]), parts)[0, 0], atol=0.06)


def test_the_final_training_keeps_the_tested_scores_and_never_sees_later_readings(monkeypatch, capsys):
    from ml_engine.forecasting import station_trees

    data, fits, saved = readings(1400), [], []
    tested = StationTrees(STATIONS, [(Rise(), Rise())] * len(HORIZONS_H))
    info = {"rmse": [1, 2], "test_from": "2026-10-01", "test_to": "2026-12-29", "spread": [0.1], "spread_unseen": [0.2], "inside_range": [0.7]}
    monkeypatch.setattr(station_trees, "load", lambda path: (tested, info))
    monkeypatch.setattr(station_trees, "history", lambda city, pollutant, ids: (data, STATIONS, pd.DataFrame()))
    monkeypatch.setattr(station_trees, "_fit_pair", lambda fit, val: fits.append(len(fit[1]) + len(val[1])) or (Rise(), Rise()))
    monkeypatch.setattr(station_trees, "save", lambda model, info, path: saved.append((model, info)))
    station_trees.refit("mumbai", "2026-12-20", test_from="2026-12-21")
    assert not saved and capsys.readouterr().out.count("saved") == len(HORIZONS_H)
    usable = (pd.Timestamp("2026-12-20") - data.index[station_trees.WEEK_H]) / pd.Timedelta(hours=1) - max(HORIZONS_H)
    assert set(fits) == {int(usable) * 12}
    station_trees.refit("mumbai", "2027-01-01")
    (kept, before), (model, after) = saved  # the tested version stays available
    assert kept is tested and before == info and len(model.models) == len(HORIZONS_H)
    assert after == {**info, "refit_until": "2026-12-29", "spread": [0.2], "inside_range": [0.8] * len(HORIZONS_H)}

    info["refit_until"] = "2026-12-29"  # it has learned the test days: no comparison with it, no second training from it
    for again in (lambda: station_trees.refit("mumbai", "2027-01-01", test_from="2026-12-01"), lambda: station_trees.train_extra("mumbai", "no2", "quick")):
        with pytest.raises(SystemExit, match="learned the test days"):
            again()


def test_a_sensor_that_repeats_a_value_is_left_out_and_real_air_is_not():
    from ml_engine.forecasting.station_convlstm import without_stuck

    data = readings(400)
    data[3] = 34.5 + 0.3 * np.sin(np.arange(400))  # never moves
    data.iloc[100:200, 4] = 7.6  # stuck for a while
    data[5] = 5 + 3 * np.sin(np.arange(400) * np.pi / 12)  # clean monsoon air still has its daily rhythm
    clean = without_stuck(data)
    assert clean[3].isna().all() and clean[5].notna().all() and clean[4].iloc[105:195].isna().all()
    assert clean[4].iloc[:90].notna().all() and clean[4].iloc[210:].notna().all() and clean.iloc[-48:][4].notna().all()
    assert without_stuck(data.iloc[-72:])[3].isna().all()  # and live, with a few days only


def test_an_hourly_value_is_not_known_during_its_hour():
    from ml_engine.forecasting import station_trees

    values, quarters = np.full((200, 2), 20.0, np.float32), np.full((201, 4, 2), 20.0, np.float32)
    quarters[190] = np.array([[50, 10], [50, 20], [50, 30], [50, 40]])  # station 0 sent one hourly value, station 1 four
    model = StationTrees(STATIONS.iloc[:2])
    x = station_trees._quick_inputs(model, values, np.arange(200) % 24, quarters, np.full((200, 2), 3), np.array([189]), 1)[0]
    after = x[:, -7:-4]  # the quarters of the next hour, against this hour
    assert np.isnan(after[0]).all() and after[1].tolist() == [-10, 0, 10]


def test_live_forecasts_are_kept_once_and_scored_only_for_hours_that_were_still_to_come(monkeypatch, tmp_path):
    from ml_engine.forecasting import station_trees

    monkeypatch.setattr(station_trees, "ISSUED", tmp_path)
    data = readings(60)
    out = forecast(StationTrees(STATIONS, [(Rise(), Rise())] * len(HORIZONS_H)), {}, data)
    made = LATEST + pd.Timedelta(hours=2, minutes=10)
    for _ in range(2):  # asked again before a newer reading
        station_trees.keep_issued(out, "mumbai", "no2", made)
    assert len((tmp_path / "mumbai_no2.jsonl").read_text().splitlines()) == 1
    later = pd.DataFrame({i: float(data.iloc[-1, i]) + 4 + np.tile([0.0, 30], 20) for i in range(12)},
                         index=pd.date_range(LATEST + pd.Timedelta(hours=1), periods=40, freq="h"))  # the odd hours come true
    monkeypatch.setattr(station_trees, "fetch_recent", lambda ids, *a: later)
    monkeypatch.setattr(station_trees, "without_stuck", lambda r: r)
    score = station_trees.score_issued("mumbai", "no2", LATEST + pd.Timedelta(hours=8))
    assert score["scored"] == 24 and score["by_hours_from_now"]["(0, 3]"]["rmse"] < 0.06  # +1 and +2 h were already over when it was made
    assert score["by_hours_from_now"]["(3, 6]"]["rmse"] > 29  # +6 h after the reading
    assert station_trees.score_issued("delhi", "no2", made) == {"forecasts": 0, "scored": 0}


def test_weather_is_from_runs_already_published_and_a_gap_means_no_weather(monkeypatch):
    from ml_engine.forecasting import weather as wx

    now = pd.Timestamp("2026-12-20 10:20")
    hours = pd.date_range("2026-12-08", "2026-12-22 23:00", freq="h")
    hourly = {"time": hours.strftime("%Y-%m-%dT%H:%M"), **{f"{n}_previous_day{d}": np.full(len(hours), 100.0 * d) for d in (1, 2) for n in wx.NAMES}}
    table = wx.table_of(hourly)
    assert table.index[0] == pd.Timestamp("2026-12-08 01:00")  # hour ending
    window = pd.date_range("2026-12-13 09:00", "2026-12-20 09:00", freq="h")
    weather, at = wx.weather_of(table, window), np.array([len(window) - 1])
    assert wx.features(weather, at, 12)[0, 3] == 100 and wx.features(weather, at, 18)[0, 3] == 200  # temperature of the run 1 and 2 days before
    assert np.isfinite(wx.features(weather, at, 24)).all()
    monkeypatch.setattr(wx, "fetch", lambda *a, **k: table)
    assert wx.live("delhi", now) is table
    table.iloc[200, 3] = np.nan
    assert wx.live("delhi", now) is None

    for error in (TimeoutError(), http.client.IncompleteRead(b"{")):  # no answer, or one that was cut off
        def down(*a, **k):
            raise error

        monkeypatch.setattr(wx, "fetch", down)
        assert wx.live("delhi", now) is None


@pytest.mark.parametrize("damage", ["", "\n", '{"made": "2026-12-'])
def test_a_damaged_log_is_repaired_by_the_next_forecast(monkeypatch, tmp_path, damage):
    from ml_engine.forecasting import station_trees

    monkeypatch.setattr(station_trees, "ISSUED", tmp_path)
    log = tmp_path / "mumbai_no2.jsonl"
    log.write_text(damage)
    out = forecast(StationTrees(STATIONS, [(Rise(), Rise())] * len(HORIZONS_H)), {}, readings(60))
    for _ in range(2):
        station_trees.keep_issued(out, "mumbai", "no2", LATEST)
    assert [x["latest"] for x in station_trees._issued(log)] == [out["latest_reading"]]


def test_a_log_that_cannot_be_written_does_not_fail_the_forecast(monkeypatch, tmp_path, capsys):
    from ml_engine.forecasting import station_trees

    def full(*a):
        raise OSError("disk full")

    model = StationTrees(STATIONS, [(Rise(), Rise())] * len(HORIZONS_H))
    monkeypatch.setattr("sys.argv", ["station_trees", "predict", "--city", "mumbai"])
    monkeypatch.setattr(station_trees, "model_path", lambda *a: tmp_path)
    monkeypatch.setattr(station_trees, "load", lambda path: (model, {}))
    monkeypatch.setattr(station_trees, "fetch_quarters", lambda *a: None)
    monkeypatch.setattr(station_trees, "hourly_means", lambda q: readings(60))
    monkeypatch.setattr(station_trees, "without_stuck", lambda r: r)
    monkeypatch.setattr(station_trees, "keep_issued", full)
    station_trees.main()
    said = capsys.readouterr()
    assert '"stations"' in said.out and "disk full" in said.err


def test_a_saved_model_with_weather_forecasts_from_live_readings(tmp_path):
    """Also one from before the weekly inputs, as Delhi's PM2.5: it once asked for too few hours."""
    import lightgbm as lgb
    import xgboost as xgb

    from ml_engine.forecasting import weather as wx
    from ml_engine.forecasting.station_trees import WEATHER_H

    data = readings(400)
    values, hours, at = data.to_numpy(np.float32), data.index.hour.to_numpy(), np.arange(200, 370)
    index = pd.date_range(data.index[0], LATEST + pd.Timedelta(hours=30), freq="h")
    table = pd.DataFrame(np.random.default_rng(3).uniform(0, 10, (len(index), 12)), index)
    weather = wx.weather_of(table, data.index)
    model = StationTrees(STATIONS, hourly=usual_hours(values, hours), weekly=False)
    fit = lambda x, y: (xgb.XGBRegressor(n_estimators=5).fit(x, y), lgb.LGBMRegressor(n_estimators=5, verbose=-1).fit(x, y))  # noqa: E731
    for h in HORIZONS_H:
        y = (values[at + h] - values[at]).ravel()
        model.models.append(fit(model._features(values, hours, at, h).reshape(len(y), -1), y))
        if h in WEATHER_H:
            model.weather.append(fit(model._with_weather(values, hours, at, h, weather).reshape(len(y), -1), y))
    save(model, {}, tmp_path / "m.joblib")
    loaded, last = load(tmp_path / "m.joblib")[0], np.array([399])
    with_weather, without = loaded.predict(values, hours, last, weather=weather)[0], loaded.predict(values, hours, last)[0]
    assert np.array_equal(with_weather[:3], without[:3]) and not np.allclose(with_weather[3:], without[3:])
    out = forecast(loaded, {}, data, weather=lambda window: wx.weather_of(table, window))
    np.testing.assert_allclose([s["horizons"][-1]["value"] for s in out["stations"]], with_weather[-1], atol=0.06)
