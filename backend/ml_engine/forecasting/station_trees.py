"""XGBoost + LightGBM forecast of NO2 and PM2.5 at CPCB stations, 1 to 24 hours after their latest hourly reading.

For NO2: same readings, stations, test days and output as station_convlstm.py, which it beats in both cities. The two models
predict the change from the latest reading and are averaged; only what is known in real time goes in.

    python -m ml_engine.forecasting.station_trees train --city mumbai   # needs cache/hindcast/<city>
    python -m ml_engine.forecasting.station_trees predict --city mumbai # live CPCB readings -> JSON
    ... download-quarters / train-quarters --city mumbai   # adds the 15-minute readings to its NO2 forecast for the next hours
    ... train-weather --city delhi --pollutant pm25   # adds the weather forecast to the later hours
    ... refit --city mumbai   # last step: the tested model once more, now with the test months; the scores stay those of the tested one
    ... score-live --city mumbai   # how the forecasts that the app really made turned out
    ... download / train / predict --city mumbai --pollutant pm25   # the same for PM2.5; pollutants without a trained model give the readings only

Do not import torch here: its libomp and those of xgboost / lightgbm crash together on macOS.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .station_convlstm import (HISTORY_H, MIN_STATIONS, MODEL_DIR, QUARTER, TEST_FROM, TRAIN_UNTIL, fetch_quarters, fetch_recent,
                               forecast, hourly_means, load_history, without_stuck)
from . import weather as wx

NAME = "XGBoost + LightGBM"
HORIZONS_H = (1, 2, 3, 6, 9, 12, 18, 24)  # readings can arrive 10 h late, so the ConvLSTM's 6 h are not always enough
QUICK_H = (1, 2, 3)  # the 15-minute readings help only here
WEATHER_H = (6, 9, 12, 18, 24)  # tested for these
WEEK_H = 168  # the features look back one week
RANGE = 0.8  # share of the readings that should fall inside the given range


class StationTrees:
    """``stations``: lat, lon, mean (training-period mean, ug/m3), indexed by sensor id."""

    horizons = HORIZONS_H

    def __init__(self, stations: pd.DataFrame, models: list | None = None, hourly: np.ndarray | None = None, weekly: bool = True):
        self.weekly = weekly  # False: a model trained before the features of the last week were added
        self.history_h = WEEK_H + 1 if weekly else HISTORY_H  # hours of readings that a forecast needs
        self.stations, self.models = stations, models or []  # one (xgboost, lightgbm) pair per horizon
        self.quick: list = []  # pairs for QUICK_H that also read the 15-minute values; empty: the hourly ones
        self.weather: list = []  # pairs for WEATHER_H that also read the weather forecast. shortcut: no model has both, their scores would need merging
        self.hourly = np.zeros((24, len(stations)), np.float32) if hourly is None else hourly  # usual NO2 of the hour minus the mean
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
        if self.weekly:
            columns += self._week(readings, hours, at, horizon)
        return np.stack([np.broadcast_to(c, now.shape) for c in columns], -1).astype(np.float32)

    def _week(self, readings, hours, at, horizon) -> list[np.ndarray]:
        """What usually happens between this hour and the target hour, from the last seven days."""
        week = readings[at - np.arange(WEEK_H)[:, None]]
        days = 24 * np.arange(1, 8)[:, None]
        then, same = readings[at - days], readings[at - days + horizon]  # this hour and the target hour on each day
        now, target_hour, this_hour = readings[at], self.hourly[(hours[at] + horizon) % 24], self.hourly[hours[at]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            city_then, city_same = np.nanmean(then, 2), np.nanmean(same, 2)
            city = [np.nanmean(city_same - city_then, 0), np.nanmean(now, 1) - np.nanmean(city_then, 0), np.nanstd(now, 1),
                    np.nanmean(week[:24], (0, 2)), np.nanmean(week[24:48], (0, 2))]
            return [np.nanmean(same, 0), np.nanstd(same, 0), np.nanmean(same - then, 0), same[1], same[1] - then[1],
                    np.nanmean(week, 0), np.nanmean(week[:72], 0), np.nanmax(week, 0), week[4] - week[8], now - np.nanmean(then, 0),
                    *(c[:, None] for c in city), target_hour, this_hour, target_hour - this_hour]

    def _quarter_features(self, readings: np.ndarray, quarters: np.ndarray, at: np.ndarray) -> np.ndarray:
        """(len(at), stations, features): the last hour and what is already known of the next one, against the last hour's mean.
        ``quarters``: as ``quarters_of``, one row longer than ``readings``."""
        now, this, after = readings[at], quarters[at], quarters[at + 1][:, :3]
        latest = now.copy()
        for part in (*this.swapaxes(0, 1), *after.swapaxes(0, 1)):
            latest = np.where(np.isfinite(part), part, latest)
        rise = latest - now
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.stack([*(this[:, m] - now for m in range(4)), *(after[:, m] - now for m in range(3)), rise, np.nanstd(this, 1),
                             np.isfinite(after).sum(1), np.broadcast_to(np.nanmean(rise, 1, keepdims=True), now.shape)], -1).astype(np.float32)

    def _with_weather(self, readings, hours, at, horizon, weather) -> np.ndarray:
        x, w = self._features(readings, hours, at, horizon), wx.features(weather, at, horizon)
        return np.concatenate([x, np.broadcast_to(w[:, None], (*x.shape[:2], w.shape[1]))], -1)

    def predict(self, readings: np.ndarray, hours: np.ndarray, at: np.ndarray, quarters: np.ndarray | None = None,
                weather: np.ndarray | None = None) -> np.ndarray:
        """(len(at), horizons, stations) in ug/m3."""
        out, quick = [], dict(zip(QUICK_H, self.quick)) if quarters is not None else {}
        windy = dict(zip(WEATHER_H, self.weather)) if weather is not None else {}
        for horizon, pair in zip(HORIZONS_H, self.models):
            if horizon in windy:
                x, pair = self._with_weather(readings, hours, at, horizon, weather), windy[horizon]
            else:
                x = self._features(readings, hours, at, horizon)
            if horizon in quick:
                x, pair = np.concatenate([x, self._quarter_features(readings, quarters, at)], -1), quick[horizon]
            change = np.mean([m.predict(x.reshape(-1, x.shape[-1])) for m in pair], axis=0)
            out.append(np.clip(readings[at] + change.reshape(x.shape[:2]), 0, None))
        return np.stack(out, 1)


def quarters_of(quarters: pd.DataFrame, hours: pd.DatetimeIndex, sensor_ids) -> np.ndarray:
    """(hours + 1, 4, stations): the quarters of each hour ending, and of the hour after the last one."""
    hours = hours.append(hours[-1:] + pd.Timedelta(hours=1))
    return np.stack([quarters.reindex(index=hours - m * QUARTER, columns=sensor_ids).to_numpy(np.float32) for m in (3, 2, 1, 0)], 1)


def usual_hours(training: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """(24, stations): mean of each hour of the day minus the station's mean."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return (np.stack([np.nanmean(training[hours == h], 0) for h in range(24)]) - np.nanmean(training, 0)).astype(np.float32)


def save(model: StationTrees, info: dict, path: Path) -> None:
    """In the libraries' own formats. Pickled boosters from another computer failed with "input stream corrupted"."""
    pack = lambda models: [(bytes(x.get_booster().save_raw("ubj")), getattr(g, "booster_", g).model_to_string()) for x, g in models]  # noqa: E731
    joblib.dump({"stations": model.stations, "hourly": model.hourly, "weekly": model.weekly, "boosters": pack(model.models),
                 "quick": pack(model.quick), "weather": pack(model.weather), "info": info}, path, compress=3)


def load(path: Path) -> tuple[StationTrees, dict]:
    import lightgbm as lgb
    import xgboost as xgb

    def unpack(boosters: list) -> list:
        pairs = []
        for raw, text in boosters:
            booster = xgb.XGBRegressor()
            booster.load_model(bytearray(raw))
            pairs.append((booster, lgb.Booster(model_str=text)))
        return pairs

    saved = joblib.load(path)
    model = StationTrees(saved["stations"], unpack(saved["boosters"]), saved["hourly"], saved["weekly"])
    model.quick, model.weather = unpack(saved.get("quick", [])), unpack(saved.get("weather", []))
    if model.weather:
        model.history_h = WEEK_H + 1  # its inputs look back a week, also in a model whose readings do not
    return model, saved["info"]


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
    if pollutant == "no2":  # its history has its own folder, which the ConvLSTM reads too
        from .station_history import download as download_no2

        download_no2(city, "2025-02-01", str((now - pd.Timedelta(days=1)).date()))
        return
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


def history(city: str, pollutant: str = "no2", sensor_ids=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Hourly readings, stations, and the 15-minute readings (NO2 only, else empty), all without stuck sensors."""
    folder = Path("cache/hindcast") / city
    readings, stations = load_history(folder, pollutant, HIGHEST[pollutant])
    ids = readings.columns if sensor_ids is None else sensor_ids
    readings = readings.reindex(columns=ids)
    fine = _quarter_history(folder, ids) if pollutant == "no2" else pd.DataFrame()
    if len(fine):
        readings = without_stuck(readings.combine_first(hourly_means(fine)).asfreq("h"))  # the hourly files end earlier
    return readings, stations, fine


def same_hour(values: np.ndarray, at: np.ndarray, horizon: int) -> np.ndarray:
    """The simplest fair guess: the mean of the target hour over the last seven days."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack([values[at + horizon - 24 * d] for d in range(1, 8)]), 0)


def train(city: str, pollutant: str = "no2") -> None:
    """Same split as station_convlstm.train: every sixth week of the training period stops the training, the test is unseen."""
    readings, stations, _ = history(city, pollutant)
    values, hours = readings.to_numpy(np.float32), readings.index.hour.to_numpy()
    usable = np.flatnonzero((np.isfinite(values).sum(1) >= MIN_STATIONS) & (np.arange(len(values)) >= WEEK_H)
                            & (np.arange(len(values)) + max(HORIZONS_H) < len(values)))
    fit = usable[readings.index[usable] < TRAIN_UNTIL]
    val_week = (fit // 168) % 6 == 5
    test = usable[readings.index[usable] >= TEST_FROM][::2]
    hourly = usual_hours(values[readings.index < TRAIN_UNTIL], hours[readings.index < TRAIN_UNTIL])
    model = StationTrees(stations, hourly=hourly)

    def rows(at, horizon):
        change = values[at + horizon] - values[at]
        known = np.isfinite(change)
        return model._features(values, hours, at, horizon)[known], change[known]

    for horizon in HORIZONS_H:
        (x, y), val = rows(fit[~val_week], horizon), rows(fit[val_week], horizon)
        model.models.append(_fit_pair((x, y), val))

    def rmse(pred, at):
        error = np.stack([pred[:, k] - values[at + h] for k, h in enumerate(HORIZONS_H)])
        return [round(float(np.sqrt(np.nanmean(e**2))), 2) for e in error]

    # Range around a forecast, from the errors in the validation weeks: they grow with the level
    val_at = fit[val_week]
    pred_val, pred_test = model.predict(values, hours, val_at), model.predict(values, hours, test)
    miss = lambda pred, at, k, h: np.abs(pred[:, k] - values[at + h]) / (10 + pred[:, k])  # noqa: E731
    spread = [round(float(np.nanquantile(miss(pred_val, val_at, k, h), RANGE)), 3) for k, h in enumerate(HORIZONS_H)]
    inside = [miss(pred_test, test, k, h) for k, h in enumerate(HORIZONS_H)]
    info = {"city": city, "pollutant": pollutant, "model": NAME, "horizons_h": list(HORIZONS_H), "trained_until": TRAIN_UNTIL,
            "test_from": str(readings.index[test[0]].date()), "test_to": str(readings.index[test[-1]].date()),
            "rmse_validation": rmse(pred_val, val_at),
            "rmse": rmse(pred_test, test),
            "rmse_last_reading": rmse(np.repeat(values[test][:, None], len(HORIZONS_H), 1), test),
            "rmse_same_hour": rmse(np.stack([same_hour(values, test, h) for h in HORIZONS_H], 1), test),
            "spread_unseen": [round(float(np.nanquantile(m, RANGE)), 3) for m in inside],
            "spread": spread, "inside_range": [round(float((m[np.isfinite(m)] <= s).mean()), 3) for m, s in zip(inside, spread)]}
    save(model, info, model_path(city, pollutant))
    np.savez(Path("cache/hindcast") / city / f"station_trees_test_{pollutant}.npz", pred=pred_test, at=readings.index[test].to_numpy(),
             pred_val=pred_val, at_val=readings.index[val_at].to_numpy(), sensors=readings.columns)
    print(json.dumps(info), flush=True)


def download_quarters(city: str, now: pd.Timestamp) -> None:
    """15-minute NO2 since February 2025 of the stations in ``model_path``, one file per sensor and finished month; an interrupted run resumes."""
    from concurrent.futures import ThreadPoolExecutor

    from ..ingestion.openaq import OpenAQClient, fetch_quarter_hours

    client, out = OpenAQClient(parallel=4), Path("cache/hindcast") / city / "openaq15"
    out.mkdir(parents=True, exist_ok=True)

    def fetch(job):
        sensor, month = job
        path = out / f"{sensor}_{month:%Y-%m}.csv.gz"
        if not path.exists():
            values = fetch_quarter_hours(client, sensor, str(month.date()), str((month + pd.DateOffset(months=1)).date()))
            values.rename_axis("to").rename("no2").to_csv(path)

    months = pd.date_range("2025-02-01", now - pd.DateOffset(months=1), freq="MS")
    with ThreadPoolExecutor(client.parallel) as pool:
        list(pool.map(fetch, [(s, m) for s in load(model_path(city))[0].stations.index for m in months]))


def _fit_pair(fit: tuple, val: tuple) -> tuple:
    import lightgbm as lgb
    import xgboost as xgb

    common = dict(n_estimators=1500, learning_rate=0.04, subsample=0.8, colsample_bytree=0.6, reg_lambda=5, n_jobs=4, random_state=0)
    return (xgb.XGBRegressor(**common, max_depth=6, min_child_weight=30, early_stopping_rounds=40).fit(*fit, eval_set=[val], verbose=False),
            lgb.LGBMRegressor(**common, subsample_freq=1, num_leaves=63, min_child_samples=100, verbose=-1)
            .fit(*fit, eval_set=[val], callbacks=[lgb.early_stopping(40, verbose=False)]))


def _quarter_history(folder: Path, ids) -> pd.DataFrame:
    """The files of ``download_quarters``: local quarter of an hour ending x sensor."""
    found: dict = {}
    for path in sorted((folder / "openaq15").glob("*.csv.gz")):
        found.setdefault(int(path.name.split("_")[0]), []).append(pd.read_csv(path, parse_dates=["to"]).set_index("to")["no2"])
    parts = {s: pd.concat(f).groupby(level=0).first() for s, f in found.items()}
    table = pd.DataFrame({s: v[(v > 0) & (v <= HIGHEST["no2"])] for s, v in parts.items()}, columns=ids)
    return table.asfreq(QUARTER) if len(table) else table


def _arrived(shape: tuple) -> np.ndarray:
    """How many quarters after each hour a station has sent: live they arrive a few at a time, not the same at every station."""
    rng = np.random.default_rng(0)
    return np.clip(rng.integers(0, 4, (shape[0], 1)) + rng.integers(-1, 2, shape), 0, 3)


def _quick_inputs(model: StationTrees, values, hours, quarters, arrived, at, horizon) -> np.ndarray:
    seen = quarters[at + 1].copy()
    seen[np.broadcast_to((np.ptp(seen, axis=1) == 0)[:, None], seen.shape)] = np.nan  # an hourly value in all four: not known during the hour
    seen[np.arange(4)[None, :, None] >= arrived[at][:, None]] = np.nan
    both = np.stack([quarters[at], seen], 1).reshape(-1, 4, values.shape[1])  # each hour followed by what is known of the next
    own = model._quarter_features(np.repeat(values[at], 2, 0), np.concatenate([both, both[-1:]]), np.arange(0, 2 * len(at), 2))
    return np.concatenate([model._features(values, hours, at, horizon), own], -1)


def _tested(city: str, pollutant: str) -> tuple[StationTrees, dict]:
    model, info = load(model_path(city, pollutant))
    if "refit_until" in info:
        raise SystemExit(f"This model already learned the test days (until {info['refit_until']}), a comparison would flatter it. "
                         "Start from the tested version in cache/tested_models, or train again.")
    return model, info


def refit(city: str, until: str, test_from: str | None = None, pollutant: str = "no2") -> None:
    """Trains the saved model again, same stations and settings, with the readings up to ``until``. With ``test_from`` nothing is saved: it
    prints the errors from that day on, next to those of the saved model. Otherwise it is saved with the scores of the version that was tested,
    which is kept in cache/tested_models, and with ranges as wide as that version's errors on the unseen days."""
    model, info = _tested(city, pollutant)
    ids = model.stations.index
    readings, _, fine = history(city, pollutant, ids)
    if model.quick:
        quarters = quarters_of(fine, readings.index, ids)
    if model.weather:
        weather = weather_history(city, readings.index)
    values, hours, row = readings.to_numpy(np.float32), readings.index.hour.to_numpy(), np.arange(len(readings))
    known = readings.index < until
    new = StationTrees(model.stations, hourly=usual_hours(values[known], hours[known]))
    usable = np.flatnonzero((np.isfinite(values).sum(1) >= MIN_STATIONS) & (row >= WEEK_H) & (row + max(HORIZONS_H) < len(values)))
    fit = usable[readings.index[usable] + pd.Timedelta(hours=max(HORIZONS_H)) < until]
    val_week = (fit // 168) % 6 == 5
    arrived = _arrived(values.shape)
    test = usable[readings.index[usable] >= test_from] if test_from else usable[:0]

    def work(pairs, horizons, inputs):
        for horizon, old_pair in zip(horizons, pairs):
            def rows(at):
                change = values[at + horizon] - values[at]
                ok = np.isfinite(change)
                return inputs(new, at, horizon)[ok], change[ok]

            pair = _fit_pair(rows(fit[~val_week]), rows(fit[val_week]))
            {quick: new.quick, windy: new.weather}.get(inputs, new.models).append(pair)
            if test_from:
                change, scores = values[test + horizon] - values[test], []
                for m, p in ((model, old_pair), (new, pair)):
                    x = inputs(m, test, horizon)
                    guess = np.mean([g.predict(x.reshape(-1, x.shape[-1])) for g in p], 0).reshape(x.shape[:2])
                    scores.append(float(np.sqrt(np.nanmean((guess - change) ** 2))))
                print(f"{inputs.__name__} +{horizon} h: saved {scores[0]:.2f}, until {until} {scores[1]:.2f} ({1 - scores[1] / scores[0]:+.1%})", flush=True)

    def hourly(m, at, horizon):
        return m._features(values, hours, at, horizon)

    def quick(m, at, horizon):
        return _quick_inputs(m, values, hours, quarters, arrived, at, horizon)

    def windy(m, at, horizon):
        return m._with_weather(values, hours, at, horizon, weather)

    work(model.models, HORIZONS_H, hourly)
    work(model.quick, QUICK_H, quick)
    work(model.weather, WEATHER_H, windy)
    if not test_from:
        kept = Path("cache/tested_models") / f"{model_path(city, pollutant).stem}_{info['test_to']}.joblib"
        kept.parent.mkdir(parents=True, exist_ok=True)
        save(model, info, kept)
        wide = lambda scores: {**scores, "spread": scores["spread_unseen"], "inside_range": [RANGE] * len(HORIZONS_H)}  # noqa: E731
        info = {**wide(info), **{k: wide(info[k]) for k in ("quick", "weather") if k in info}}
        save(new, {**info, "refit_until": str(readings.index[fit[-1]].date())}, model_path(city, pollutant))
        print("saved, trained until", readings.index[fit[-1]], flush=True)


def weather_history(city: str, hours: pd.DatetimeIndex) -> np.ndarray:
    path = Path("cache/hindcast") / city / "weather.csv.gz"
    if not path.exists():
        parts = []
        for start in pd.date_range(hours[0].normalize() - pd.Timedelta(days=1), hours[-1], freq="180D"):
            end = min(start + pd.Timedelta(days=179), hours[-1].normalize() + pd.Timedelta(days=1))
            parts.append(wx.fetch(city, str(start.date()), str(end.date()), timeout=90))
        pd.concat(parts).to_csv(path)
    return wx.weather_of(pd.read_csv(path, index_col=0, parse_dates=True), hours)


def train_extra(city: str, pollutant: str, kind: str) -> None:
    """Adds ``quick`` (15-minute readings) or ``weather`` to the saved model, with the split of ``train``. Saved only if, on the unseen test days,
    its error is at least 3% lower than that of the hourly pairs on average and no hour is worse."""
    model, info = _tested(city, pollutant)
    info.pop(kind, None)
    setattr(model, kind, [])
    ids = model.stations.index
    readings, _, fine = history(city, pollutant, ids)
    values, hours, row = readings.to_numpy(np.float32), readings.index.hour.to_numpy(), np.arange(len(readings))
    usable = np.flatnonzero((np.isfinite(values).sum(1) >= MIN_STATIONS) & (row >= WEEK_H) & (row + max(HORIZONS_H) < len(values)))
    fit = usable[readings.index[usable] < TRAIN_UNTIL]
    val_week = (fit // 168) % 6 == 5
    test = usable[readings.index[usable] >= TEST_FROM][::2]
    if kind == "quick":
        horizons, quarters, arrived = QUICK_H, quarters_of(fine, readings.index, ids), _arrived(values.shape)
        inputs = lambda at, horizon: _quick_inputs(model, values, hours, quarters, arrived, at, horizon)  # noqa: E731
    else:
        horizons, weather = WEATHER_H, weather_history(city, readings.index)
        inputs = lambda at, horizon: model._with_weather(values, hours, at, horizon, weather)  # noqa: E731

    def rows(at, horizon):
        change = values[at + horizon] - values[at]
        known = np.isfinite(change)
        return inputs(at, horizon)[known], change[known]

    old, scores = model.predict(values, hours, test), {k: list(info[k]) for k in ("rmse", "spread", "spread_unseen", "inside_range")}
    best, gains = old.copy(), []
    for horizon in horizons:
        pair = _fit_pair(rows(fit[~val_week], horizon), rows(fit[val_week], horizon))
        getattr(model, kind).append(pair)

        def predicted(at):
            x = inputs(at, horizon)
            return np.clip(values[at] + np.mean([m.predict(x.reshape(-1, x.shape[-1])) for m in pair], 0).reshape(x.shape[:2]), 0, None)

        rmse = lambda p, at: float(np.sqrt(np.nanmean((p - values[at + horizon]) ** 2)))  # noqa: E731
        miss = lambda p, at: np.abs(p - values[at + horizon]) / (10 + p)  # noqa: E731
        k, new, val_at = HORIZONS_H.index(horizon), predicted(test), fit[val_week]
        before, after, best[:, k] = rmse(old[:, k], test), rmse(new, test), new
        gains.append(1 - after / before)
        scores["rmse"][k], scores["spread"][k] = round(after, 2), round(float(np.nanquantile(miss(predicted(val_at), val_at), RANGE)), 3)
        inside = miss(new, test)
        scores["spread_unseen"][k] = round(float(np.nanquantile(inside, RANGE)), 3)
        scores["inside_range"][k] = round(float((inside[np.isfinite(inside)] <= scores["spread"][k]).mean()), 3)
        print(f"+{horizon} h: hourly {before:.2f}, with {kind} {after:.2f} ({gains[-1]:+.1%})", flush=True)
    np.savez(Path("cache/hindcast") / city / f"station_trees_test_{pollutant}_{kind}.npz", pred=best, at=readings.index[test].to_numpy(), sensors=ids)
    if np.mean(gains) >= 0.03 and min(gains) >= 0:
        save(model, {**info, kind: scores}, model_path(city, pollutant))
        print("PASSED and saved", scores)
    else:
        print("NOT saved: the hourly forecast stays")


ISSUED = Path(__file__).resolve().parents[2] / "cache" / "live" / "issued"


def _issued(path: Path) -> list[dict]:
    """The kept forecasts; a line that was cut off while it was written is skipped."""
    lines = []
    for text in path.read_text(errors="replace").splitlines() if path.exists() else ():
        try:
            lines.append(json.loads(text))
        except ValueError:
            continue
    return lines


def keep_issued(out: dict, city: str, pollutant: str, now: pd.Timestamp) -> None:
    """One line per live forecast, the first one for each latest reading: the only test that no training can have seen."""
    path, line = ISSUED / f"{city}_{pollutant}.jsonl", {"made": now.isoformat(timespec="minutes"), "latest": out["latest_reading"]}
    kept = _issued(path)
    if kept and kept[-1]["latest"] == line["latest"]:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    line["stations"] = {s["sensor_id"]: [s["value"], *(h["value"] for h in s["horizons"])] for s in out["stations"]}
    cut_off = path.exists() and not path.read_bytes().endswith(b"\n")
    with path.open("a") as f:
        f.write("\n" * cut_off + json.dumps(line) + "\n")


def score_issued(city: str, pollutant: str, now: pd.Timestamp) -> dict:
    """Errors of the kept live forecasts by hours after they were made, for the hours that were still to come then."""
    path = ISSUED / f"{city}_{pollutant}.jsonl"
    lines = _issued(path)
    rows = [(int(s), pd.Timestamp(x["latest"]) + pd.Timedelta(hours=h), h, pd.Timestamp(x["made"]), float(v), float(values[0]))
            for x in lines for s, values in x["stations"].items() for h, v in zip(HORIZONS_H, values[1:])]
    table = pd.DataFrame(rows, columns=["sensor", "at", "after_reading", "made", "forecast", "latest"])
    table = table[(table["at"] > table["made"]) & (table["at"] <= now)]
    if not len(table):
        return {"forecasts": len(lines), "scored": 0}
    ids = sorted(table["sensor"].unique())
    seen = without_stuck(fetch_recent(ids, now, HIGHEST[pollutant], (now - table["at"].min()).days + 3))
    table["measured"] = [seen[s].get(t, np.nan) for s, t in zip(table["sensor"], table["at"])]
    table = table.dropna()
    table["ahead"] = pd.cut((table["at"] - table["made"]) / pd.Timedelta(hours=1), [0, 3, 6, 12, 24])
    rmse = lambda a: lambda d: round(float(np.sqrt(((d[a] - d["measured"]) ** 2).mean())), 2)  # noqa: E731
    return {"forecasts": len(lines), "scored": len(table), "by_hours_from_now": {
        str(k): {"values": len(d), "rmse": rmse("forecast")(d), "no_change": rmse("latest")(d)} for k, d in table.groupby("ahead", observed=True)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["download", "train", "download-quarters", "train-quarters", "train-weather", "refit", "predict", "score-live"])
    parser.add_argument("--city", required=True)
    parser.add_argument("--until", default=None, help="refit: first day that is not used (default: all readings)")
    parser.add_argument("--test-from", default=None, help="refit: only compare from this day on, save nothing")
    parser.add_argument("--pollutant", default="no2", choices=list(HIGHEST))
    args = parser.parse_args()
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    if args.command == "download":
        return download(args.city, args.pollutant, now)
    if args.command == "train":
        return train(args.city, args.pollutant)
    if args.command == "download-quarters":
        return download_quarters(args.city, now)
    if args.command == "train-quarters":
        return train_extra(args.city, "no2", "quick")
    if args.command == "train-weather":
        return train_extra(args.city, args.pollutant, "weather")
    if args.command == "refit":
        return refit(args.city, args.until or str(now.date()), args.test_from, args.pollutant)
    if args.command == "score-live":
        return print(json.dumps(score_issued(args.city, args.pollutant, now), indent=1))
    path = model_path(args.city, args.pollutant)
    if not path.exists():
        model, readings = live_readings(args.city, args.pollutant, now)
        print(json.dumps(forecast(model, {"model": "CPCB readings"}, readings)))
        return
    model, info = load(path)
    days = model.history_h // 24 + 2
    quarters = fetch_quarters(model.stations.index, now, HIGHEST[args.pollutant], days)
    better, more = {k: info.pop(k, {}) for k in ("quick", "weather")}, {}
    if model.quick:
        more["quarters"] = lambda hours: quarters_of(quarters, hours, model.stations.index)
        info.update(better["quick"])
    weather = wx.live(args.city, now) if model.weather else None
    if weather is not None:
        more["weather"] = lambda hours: wx.weather_of(weather, hours)
        info.update({**better["weather"], "weather": "Open-Meteo"})
    out = forecast(model, info, without_stuck(hourly_means(quarters)), **more)
    print(json.dumps(out))
    try:
        keep_issued(out, args.city, args.pollutant, now)
    except Exception as exc:  # noqa: BLE001 - the forecast is already printed: its log must never fail it
        print(f"The forecast was not added to the log: {exc!r}", file=sys.stderr)


if __name__ == "__main__":
    main()
