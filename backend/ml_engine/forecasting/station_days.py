"""Average of each coming day at the CPCB stations: three days for NO2, one for PM2.5.

Only the days that passed the test on unseen months are made (``DAYS``). "Day 1" is the 24 hours after the latest reading.
Only the stations' own readings go in: on the same test, weather forecasts and CAMS changed the error of these days by 3% or less.

    python -m ml_engine.forecasting.station_days --city mumbai --pollutant no2   # needs cache/hindcast/<city>

The live forecast adds these days in station_trees.py. Do not import torch here (see there).
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .station_convlstm import MIN_STATIONS, MODEL_DIR, TEST_FROM, TRAIN_UNTIL, load_history
from .station_trees import HIGHEST, NAME, RANGE, WEEK_H, StationTrees, load, save, usual_hours

DAYS = {"no2": 3, "pm25": 1}
DAY_HOURS = 16  # readings that an average of 24 hours needs


def _mean(readings: np.ndarray, hours: int, needed: int) -> np.ndarray:
    """Average of the last ``hours`` up to each hour, per station; NaN with fewer than ``needed`` readings."""
    return pd.DataFrame(readings).rolling(hours, min_periods=needed).mean().to_numpy(np.float32)


class StationDays(StationTrees):
    """``models``: one (xgboost, lightgbm) pair per day, which predict the change from the last 24 hours' average."""

    def _day_features(self, readings: np.ndarray, times: pd.DatetimeIndex, at: np.ndarray, day: int) -> np.ndarray:
        base = self._features(readings, times.hour.to_numpy(), at, 24)
        last, shape = _mean(readings, 24, DAY_HOURS), base.shape[:2]
        season = 2 * np.pi * times[at].dayofyear.to_numpy() / 365
        sunday = (times[at] + pd.Timedelta(days=day)).dayofweek.to_numpy() == 6
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # no station with enough readings
            city = np.nanmean(last[at], axis=1)
        extra = [last[at], _mean(readings, 72, 40)[at], _mean(readings, 168, 90)[at], last[at] - last[at - 24],
                 *(c[:, None] for c in (city, np.sin(season), np.cos(season), sunday))]
        return np.concatenate([base, np.stack([np.broadcast_to(c, shape) for c in extra], -1)], -1).astype(np.float32)

    def predict_days(self, readings: np.ndarray, times: pd.DatetimeIndex, at: np.ndarray) -> np.ndarray:
        """(len(at), days, stations) in ug/m3; NaN for a station without an average of the last 24 hours."""
        last, out = _mean(readings, 24, DAY_HOURS)[at], []
        for day, pair in enumerate(self.models, 1):
            x = self._day_features(readings, times, at, day)
            change = np.mean([m.predict(x.reshape(-1, x.shape[-1])) for m in pair], axis=0)
            out.append(np.clip(last + change.reshape(last.shape), 0, None))
        return np.stack(out, 1)


def model_path(city: str, pollutant: str) -> Path:
    return MODEL_DIR / f"station_days_{city}_{pollutant}.joblib"


def add_days(result: dict, readings: pd.DataFrame, city: str, pollutant: str) -> dict:
    """``result`` of station_convlstm.forecast with ``days`` at each station and their test scores in ``days_accuracy``;
    unchanged without a model for this city and pollutant."""
    path = model_path(city, pollutant)
    if not path.exists():
        return result
    model, info = load(path, StationDays)
    issued = pd.Timestamp(result["latest_reading"])
    window = readings.reindex(index=pd.date_range(issued - pd.Timedelta(hours=WEEK_H), issued, freq="h"), columns=model.stations.index)
    pred = model.predict_days(window.to_numpy(np.float32), window.index, np.array([WEEK_H]))[0]
    column = {int(sid): j for j, sid in enumerate(model.stations.index)}
    for station in result["stations"]:
        if station["sensor_id"] not in column:
            continue
        j = column[station["sensor_id"]]
        station["day_readings"] = int(window.iloc[-24:, j].notna().sum())  # of the last 24 hours; ``DAY_HOURS`` are needed
        station["days"] = [{"day": k, "from": (issued + pd.Timedelta(days=k - 1)).isoformat(), "to": (issued + pd.Timedelta(days=k)).isoformat(),
                            "value": round(float(v), 1), "low": round(max(0.0, float(v - s * (10 + v))), 1), "high": round(float(v + s * (10 + v)), 1)}
                           for k, (v, s) in enumerate(zip(pred[:, j], info["spread"]), 1) if np.isfinite(v)]
    return {**result, "days_accuracy": {**info, "needs": DAY_HOURS}}


def train(city: str, pollutant: str) -> dict:
    """Trained until ``TRAIN_UNTIL`` and tested from ``TEST_FROM``, like station_trees.train; the gaps around each validation
    week and before the test keep the hours that are forecast in one part out of the other."""
    import lightgbm as lgb
    import xgboost as xgb

    readings, stations = load_history(Path("cache/hindcast") / city, pollutant, HIGHEST[pollutant])
    values, times, days = readings.to_numpy(np.float32), readings.index, DAYS[pollutant]
    last, week = _mean(values, 24, DAY_HOURS), _mean(values, 168, 90)
    at = np.arange(WEEK_H + 1, len(values) - 24 * days, 3)
    at = at[np.isfinite(values[at]).sum(1) >= MIN_STATIONS]
    fit, test = at[times[at] + pd.Timedelta(days=days) < TRAIN_UNTIL], at[times[at] >= TEST_FROM]
    part, hour = (fit // 168) % 6, fit % 168
    val = fit[part == 5]
    fit = fit[(part < 5) & ~((part == 4) & (hour >= 168 - 24 * days)) & ~((part == 0) & (hour < 24 * days))]
    seen = times < TRAIN_UNTIL
    model = StationDays(stations, hourly=usual_hours(values[seen], times[seen].hour.to_numpy()))
    common = dict(n_estimators=900, learning_rate=0.04, subsample=0.8, colsample_bytree=0.5, reg_lambda=5, n_jobs=2, random_state=0)

    def rows(at, day):
        change = last[at + 24 * day] - last[at]
        known = np.isfinite(change)
        return model._day_features(values, times, at, day)[known], change[known]

    for day in range(1, days + 1):
        (x, y), check = rows(fit, day), rows(val, day)
        model.models.append((
            xgb.XGBRegressor(**common, max_depth=5, min_child_weight=50, early_stopping_rounds=40).fit(x, y, eval_set=[check], verbose=False),
            lgb.LGBMRegressor(**common, subsample_freq=1, num_leaves=31, min_child_samples=200, verbose=-1)
            .fit(x, y, eval_set=[check], callbacks=[lgb.early_stopping(40, verbose=False)])))

    actual = lambda at: np.stack([last[at + 24 * d] for d in range(1, days + 1)], 1)  # noqa: E731
    pred_val, pred = model.predict_days(values, times, val), model.predict_days(values, times, test)
    off = lambda p, at: np.abs(p - actual(at)) / (10 + p)  # noqa: E731
    spread = [round(float(np.nanquantile(off(pred_val, val)[:, k], RANGE)), 3) for k in range(days)]
    inside, both = off(pred, test), np.isfinite(pred) & np.isfinite(actual(test)) & np.isfinite(week[test])[:, None]
    rmse = lambda p: [round(float(np.sqrt(np.mean((p - actual(test))[:, k][both[:, k]] ** 2))), 2) for k in range(days)]  # noqa: E731
    info = {"city": city, "pollutant": pollutant, "model": NAME, "days": days, "trained_until": TRAIN_UNTIL,
            "test_from": str(times[test[0]].date()), "test_to": str(times[test[-1]].date()), "rmse": rmse(pred),
            "rmse_last_day": rmse(np.repeat(last[test][:, None], days, 1)), "rmse_last_week": rmse(np.repeat(week[test][:, None], days, 1)),
            "spread": spread, "inside_range": [round(float((inside[:, k][both[:, k]] <= s).mean()), 3) for k, s in enumerate(spread)]}
    save(model, info, model_path(city, pollutant))
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--city", required=True)
    parser.add_argument("--pollutant", required=True, choices=list(DAYS))
    args = parser.parse_args()
    print(json.dumps(train(args.city, args.pollutant)))


if __name__ == "__main__":
    main()
