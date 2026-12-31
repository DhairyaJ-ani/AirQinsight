"""XGBoost + LightGBM forecast of NO2 at CPCB stations, 1 / 2 / 3 / 6 hours after their latest hourly reading.

Same readings, stations, test days and output as station_convlstm.py, which it beats in both cities. The two models
predict the change from the latest reading and are averaged; only what is known in real time goes in.

    python -m ml_engine.forecasting.station_trees train --city mumbai   # needs cache/hindcast/<city>
    python -m ml_engine.forecasting.station_trees predict --city mumbai # live CPCB readings -> JSON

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

from .station_convlstm import (HISTORY_H, HORIZONS_H, MIN_STATIONS, MODEL_DIR, TEST_FROM, TRAIN_UNTIL, fetch_recent,
                               forecast, load_history)

NAME = "XGBoost + LightGBM"
WEEK_H = 168  # the features look back one week
RANGE = 0.8  # share of the readings that should fall inside the given range


class StationTrees:
    """``stations``: lat, lon, mean (training-period mean, ug/m3), indexed by sensor id."""

    history_h = WEEK_H + 1  # hours of readings that a forecast needs

    def __init__(self, stations: pd.DataFrame, models: list | None = None, hourly: np.ndarray | None = None):
        self.stations, self.models = stations, models or []  # one (xgboost, lightgbm) pair per horizon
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

    def predict(self, readings: np.ndarray, hours: np.ndarray, at: np.ndarray) -> np.ndarray:
        """(len(at), horizons, stations) in ug/m3."""
        out = []
        for horizon, pair in zip(HORIZONS_H, self.models):
            x = self._features(readings, hours, at, horizon)
            change = np.mean([m.predict(x.reshape(-1, x.shape[-1])) for m in pair], axis=0)
            out.append(np.clip(readings[at] + change.reshape(x.shape[:2]), 0, None))
        return np.stack(out, 1)


def usual_hours(training: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """(24, stations): mean of each hour of the day minus the station's mean."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return (np.stack([np.nanmean(training[hours == h], 0) for h in range(24)]) - np.nanmean(training, 0)).astype(np.float32)


def save(model: StationTrees, info: dict, path: Path) -> None:
    """In the libraries' own formats. Pickled boosters from another computer failed with "input stream corrupted"."""
    pairs = [(bytes(x.get_booster().save_raw("ubj")), g.booster_.model_to_string()) for x, g in model.models]
    joblib.dump({"stations": model.stations, "hourly": model.hourly, "boosters": pairs, "info": info}, path, compress=3)


def load(path: Path) -> tuple[StationTrees, dict]:
    import lightgbm as lgb
    import xgboost as xgb

    saved, pairs = joblib.load(path), []
    for raw, text in saved["boosters"]:
        booster = xgb.XGBRegressor()
        booster.load_model(bytearray(raw))
        pairs.append((booster, lgb.Booster(model_str=text)))
    return StationTrees(saved["stations"], pairs, saved["hourly"]), saved["info"]


def model_path(city: str) -> Path:
    return MODEL_DIR / f"station_trees_{city}.joblib"


def train(city: str) -> None:
    """Same split as station_convlstm.train: every sixth week of the training period stops the training, the test is unseen."""
    import lightgbm as lgb
    import xgboost as xgb

    readings, stations = load_history(Path("cache/hindcast") / city)
    values, hours = readings.to_numpy(np.float32), readings.index.hour.to_numpy()
    usable = np.flatnonzero((np.isfinite(values).sum(1) >= MIN_STATIONS) & (np.arange(len(values)) >= WEEK_H)
                            & (np.arange(len(values)) + max(HORIZONS_H) < len(values)))
    fit = usable[readings.index[usable] < TRAIN_UNTIL]
    val_week = (fit // 168) % 6 == 5
    test = usable[readings.index[usable] >= TEST_FROM][::2]
    hourly = usual_hours(values[readings.index < TRAIN_UNTIL], hours[readings.index < TRAIN_UNTIL])
    model, common = StationTrees(stations, hourly=hourly), dict(n_estimators=1500, learning_rate=0.04, subsample=0.8, colsample_bytree=0.6,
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

    # Range around a forecast, from the errors in the validation weeks: they grow with the level
    val_at = fit[val_week]
    pred_val, pred_test = model.predict(values, hours, val_at), model.predict(values, hours, test)
    miss = lambda pred, at, k, h: np.abs(pred[:, k] - values[at + h]) / (10 + pred[:, k])  # noqa: E731
    spread = [round(float(np.nanquantile(miss(pred_val, val_at, k, h), RANGE)), 3) for k, h in enumerate(HORIZONS_H)]
    inside = [miss(pred_test, test, k, h) for k, h in enumerate(HORIZONS_H)]
    info = {"city": city, "model": NAME, "horizons_h": list(HORIZONS_H), "trained_until": TRAIN_UNTIL,
            "test_from": str(readings.index[test[0]].date()), "test_to": str(readings.index[test[-1]].date()),
            "rmse_validation": rmse(pred_val, val_at),
            "rmse": rmse(pred_test, test),
            "rmse_last_reading": rmse(np.repeat(values[test][:, None], len(HORIZONS_H), 1), test),
            "spread": spread, "inside_range": [round(float((m[np.isfinite(m)] <= s).mean()), 3) for m, s in zip(inside, spread)]}
    save(model, info, model_path(city))
    np.savez(Path("cache/hindcast") / city / "station_trees_test.npz", pred=pred_test, at=readings.index[test].to_numpy(),
             pred_val=pred_val, at_val=readings.index[val_at].to_numpy(), sensors=readings.columns)
    print(json.dumps(info), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["train", "predict"])
    parser.add_argument("--city", required=True)
    args = parser.parse_args()
    if args.command == "train":
        return train(args.city)
    model, info = load(model_path(args.city))
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    print(json.dumps(forecast(model, info, fetch_recent(model.stations.index, now, days=8))))


if __name__ == "__main__":
    main()
