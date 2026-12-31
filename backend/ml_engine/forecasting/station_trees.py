"""XGBoost + LightGBM forecast of NO2 and PM2.5 at CPCB stations, 1 to 24 hours after their latest hourly reading.

For NO2: same readings, stations, test days and output as station_convlstm.py, which it beats in both cities. The two models
predict the change from the latest reading and are averaged; only what is known in real time goes in.

    python -m ml_engine.forecasting.station_trees train --city mumbai   # needs cache/hindcast/<city>
    python -m ml_engine.forecasting.station_trees predict --city mumbai # live CPCB readings -> JSON
    ... download / train / predict --city mumbai --pollutant pm25   # the same for PM2.5; pollutants without a trained model give the readings only

Do not import torch here: its libomp and those of xgboost / lightgbm crash together on macOS.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .station_convlstm import (HISTORY_H, MIN_STATIONS, MODEL_DIR, TEST_FROM, TRAIN_UNTIL, fetch_recent,
                               forecast, load_history)

NAME = "XGBoost + LightGBM"
HORIZONS_H = (1, 2, 3, 6, 9, 12, 18, 24)  # readings can arrive 10 h late, so the ConvLSTM's 6 h are not always enough


class StationTrees:
    """``stations``: lat, lon, mean (training-period mean, ug/m3), indexed by sensor id."""

    horizons = HORIZONS_H

    def __init__(self, stations: pd.DataFrame, models: list | None = None):
        self.stations, self.models = stations, models or []  # one (xgboost, lightgbm) pair per horizon
        lat, lon = stations["lat"].to_numpy(), stations["lon"].to_numpy()
        km = np.hypot((lat[:, None] - lat) * 110.57, (lon[:, None] - lon) * 111.32 * np.cos(np.radians(lat.mean())))
        self.weights = 1 / (km**2 + 1)
        np.fill_diagonal(self.weights, 0)  # "nearby" never includes the station itself

    def _features(self, readings: np.ndarray, hours: np.ndarray, at: np.ndarray, horizon: int) -> np.ndarray:
        """(len(at), stations, features) from the last HISTORY_H rows of ``readings`` (hours x stations, NaN = missing)."""
        past = readings[at - np.arange(HISTORY_H)[:, None]]  # age in hours x at x stations
        known = np.isfinite(past)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a silent station or hour stays NaN, which the trees accept
            near = (np.where(known, past, 0) @ self.weights) / np.where(known @ self.weights > 0, known @ self.weights, np.nan)
            city = np.nanmean(past, axis=2, keepdims=True)
            day = [np.nanmean(past, 0), np.nanstd(past, 0), np.nanmax(past, 0), np.nanmean(past[:6], 0)]
        now, before, oldest = past[0], 24 - horizon, HISTORY_H - 1  # ``before``: 24 h before the target hour
        clock = [f(hours[at] * np.pi / 12 + shift)[:, None] for shift in (0, horizon * np.pi / 12) for f in (np.sin, np.cos)]
        columns = [now, *(now - past[k] for k in (1, 2, 3, 6)), past[before], past[before] - past[oldest], past[oldest] - now, past[12],
                   *day, near[0], near[1], near[3], near[before],
                   city[0], city[0] - city[1], city[0] - city[3], city[before], city[before] - city[oldest], *clock,
                   *(self.stations[c].to_numpy()[None] for c in ("mean", "lat", "lon"))]
        return np.stack([np.broadcast_to(c, now.shape) for c in columns], -1).astype(np.float32)

    def predict(self, readings: np.ndarray, hours: np.ndarray, at: np.ndarray) -> np.ndarray:
        """(len(at), horizons, stations) in ug/m3."""
        out = []
        for horizon, pair in zip(HORIZONS_H, self.models):
            x = self._features(readings, hours, at, horizon)
            change = np.mean([m.predict(x.reshape(-1, x.shape[-1])) for m in pair], axis=0)
            out.append(np.clip(readings[at] + change.reshape(x.shape[:2]), 0, None))
        return np.stack(out, 1)


HIGHEST = {"no2": 500, "pm25": 984, "pm10": 984, "so2": 500, "o3": 500, "co": 20000}  # ug/m3; 985 is what a stuck CPCB dust monitor sends


class ReadingsOnly:
    """Stations of a pollutant without a trained forecast."""

    horizons = ()

    def __init__(self, stations: pd.DataFrame):
        self.stations = stations

    def predict(self, readings, hours, at):
        return np.empty((len(at), 0, readings.shape[1]))


def live_sensors(client, city: str, pollutant: str, since: str) -> pd.DataFrame:
    """CPCB sensors of ``city`` that have reported ``pollutant`` since that day: sensor_id, name, lat, lon, first (their first day)."""
    from .hindcast_data import CITY_BBOX

    places = client.get("/locations", {"bbox": ",".join(map(str, CITY_BBOX[city])), "limit": 1000})["results"]
    day = lambda p, key: ((p.get(key) or {}).get("local") or "")[:10]  # noqa: E731
    return pd.DataFrame([(s["id"], p["name"], p["coordinates"]["latitude"], p["coordinates"]["longitude"], day(p, "datetimeFirst"))
                         for p in places if p["provider"]["name"] == "CPCB" and day(p, "datetimeLast") >= since
                         for s in p["sensors"] if s["parameter"]["name"] == pollutant and s["parameter"]["units"] == "µg/m³"],
                        columns=["sensor_id", "name", "lat", "lon", "first"])


def live_readings(city: str, pollutant: str, now: pd.Timestamp) -> tuple[ReadingsOnly, pd.DataFrame]:
    """The CPCB stations of ``city`` that report ``pollutant`` now, and their last two days."""
    from ..ingestion.openaq import OpenAQClient

    stations = live_sensors(OpenAQClient(), city, pollutant, str((now - pd.Timedelta(days=2)).date())).set_index("sensor_id")
    readings = fetch_recent(stations.index, now, HIGHEST[pollutant])
    readings = readings.loc[:, readings.std() > 0]  # a sensor stuck on one value
    return ReadingsOnly(stations.loc[readings.columns]), readings


def download(city: str, pollutant: str, now: pd.Timestamp) -> None:
    """History since February 2025 for ``train``, one file per sensor and quarter: an interrupted run resumes.
    OpenAQ allows 60 requests a minute, so a city takes 10 to 20 minutes."""
    from concurrent.futures import ThreadPoolExecutor

    from ..ingestion.openaq import OpenAQClient, _fetch_hours_range

    client, out = OpenAQClient(parallel=4), Path("cache/hindcast") / city / f"openaq_{pollutant}"
    out.mkdir(parents=True, exist_ok=True)
    sensors = live_sensors(client, city, pollutant, str((now - pd.Timedelta(days=30)).date()))
    sensors.to_csv(out / "sensors.csv", index=False)

    def fetch(job):
        sensor, start = job
        end = min(start + pd.DateOffset(months=3) - pd.Timedelta(days=1), now - pd.Timedelta(days=1))
        path = out / f"sensor_{sensor.sensor_id}_{start.date()}_{end.date()}.csv.gz"
        if sensor.first <= str(end.date()) and not path.exists():
            hours = _fetch_hours_range(client, sensor.sensor_id, str(start.date()), str(end.date()))
            hours.rename(columns={"no2": pollutant}).to_csv(path, index=False)

    quarters = pd.date_range("2025-02-01", now - pd.Timedelta(days=1), freq="QS-FEB")
    with ThreadPoolExecutor(client.parallel) as pool:
        list(pool.map(fetch, [(s, q) for s in sensors.itertuples() for q in quarters]))


def model_path(city: str, pollutant: str = "no2") -> Path:
    return MODEL_DIR / f"station_trees_{city}{'' if pollutant == 'no2' else '_' + pollutant}.joblib"


def train(city: str, pollutant: str = "no2") -> None:
    """Same split as station_convlstm.train: every sixth week of the training period stops the training, the test is unseen."""
    import lightgbm as lgb
    import xgboost as xgb

    readings, stations = load_history(Path("cache/hindcast") / city, pollutant, HIGHEST[pollutant])
    values, hours = readings.to_numpy(np.float32), readings.index.hour.to_numpy()
    usable = np.flatnonzero((np.isfinite(values).sum(1) >= MIN_STATIONS) & (np.arange(len(values)) >= HISTORY_H)
                            & (np.arange(len(values)) + max(HORIZONS_H) < len(values)))
    fit = usable[readings.index[usable] < TRAIN_UNTIL]
    val_week = (fit // 168) % 6 == 5
    test = usable[readings.index[usable] >= TEST_FROM][::2]
    model, common = StationTrees(stations), dict(n_estimators=1500, learning_rate=0.04, subsample=0.8, colsample_bytree=0.6,
                                                 reg_lambda=5, n_jobs=4, random_state=0)

    def rows(at, horizon):
        change = values[at + horizon] - values[at]
        known = np.isfinite(change)
        return model._features(values, hours, at, horizon)[known], change[known]

    for horizon in HORIZONS_H:
        (x, y), val = rows(fit[~val_week], horizon), rows(fit[val_week], horizon)
        model.models.append((
            xgb.XGBRegressor(**common, max_depth=6, min_child_weight=30, early_stopping_rounds=40).fit(x, y, eval_set=[val], verbose=False),
            lgb.LGBMRegressor(**common, subsample_freq=1, num_leaves=63, min_child_samples=100, verbose=-1)
            .fit(x, y, eval_set=[val], callbacks=[lgb.early_stopping(40, verbose=False)])))

    def rmse(pred, at):
        error = np.stack([pred[:, k] - values[at + h] for k, h in enumerate(HORIZONS_H)])
        return [round(float(np.sqrt(np.nanmean(e**2))), 2) for e in error]

    info = {"city": city, "pollutant": pollutant, "model": NAME, "horizons_h": list(HORIZONS_H), "trained_until": TRAIN_UNTIL,
            "test_from": str(readings.index[test[0]].date()), "test_to": str(readings.index[test[-1]].date()),
            "rmse_validation": rmse(model.predict(values, hours, fit[val_week]), fit[val_week]),
            "rmse": rmse(model.predict(values, hours, test), test),
            "rmse_last_reading": rmse(np.repeat(values[test][:, None], len(HORIZONS_H), 1), test)}
    joblib.dump({"stations": stations, "models": model.models, "info": info}, model_path(city, pollutant), compress=3)
    print(json.dumps(info), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["download", "train", "predict"])
    parser.add_argument("--city", required=True)
    parser.add_argument("--pollutant", default="no2", choices=list(HIGHEST))
    args = parser.parse_args()
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    if args.command == "download":
        return download(args.city, args.pollutant, now)
    if args.command == "train":
        return train(args.city, args.pollutant)
    path = model_path(args.city, args.pollutant)
    if not path.exists():
        model, readings = live_readings(args.city, args.pollutant, now)
        print(json.dumps(forecast(model, {"model": "CPCB readings"}, readings)))
        return
    saved = joblib.load(path)
    model = StationTrees(saved["stations"], saved["models"])
    print(json.dumps(forecast(model, saved["info"], fetch_recent(model.stations.index, now, HIGHEST[args.pollutant]))))


if __name__ == "__main__":
    main()
