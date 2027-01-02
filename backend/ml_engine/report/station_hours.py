"""When a CPCB station in Mumbai is high: hourly NO2 and PM2.5 of November and December in two years, against the other stations.

``station_hours_mumbai.npz`` is made from the hourly OpenAQ downloads in ``cache/hindcast`` (not in git):

    python -m ml_engine.report.station_hours
"""

from __future__ import annotations

import functools
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .station_check import MIN_HOURS, STATIONS_CSV, STUCK_DAYS, latest_dir, stored_day_mean

STORE = STATIONS_CSV.with_name("station_hours_mumbai.npz")
YEARS = (2025, 2026)
PM25_LIMIT = 60  # ug/m3, India's 24-hour limit
MIN_STATIONS = 5  # other stations needed for a typical Mumbai value of one hour
MIN_SEASON_DAYS = 20
WINDOW = 4  # hours
FILL_H = 3  # longest gap that is estimated from the readings on both sides
# Hours hidden on purpose at 27 stations: typical error (RMSE, ug/m3) in Nov-Dec 2026 by length of the gap; keeping the last reading gives 8.5, 10.6, 12.3.
# A later reading alone is not enough: going back from it 2 h gives 12.0, the later reading itself 12.5.
FILL_ERROR = {1: 6, 2: 7, 3: 8}


def build(cache: Path = Path("cache/hindcast/mumbai")) -> None:
    names = dict(zip(pd.read_csv(STATIONS_CSV)["sensor_id"], pd.read_csv(STATIONS_CSV)["name"]))
    pm = pd.read_csv(cache / "openaq_pm25" / "sensors.csv")
    days = pd.DatetimeIndex([d for y in YEARS for d in pd.date_range(f"{y}-11-01", f"{y}-12-31")])
    stations = sorted(i for i in names if list(cache.glob(f"openaq/sensor_{i}_*")))  # NO2 sensors
    out = {}
    for column, folder, sensors in (("no2", "openaq", names), ("pm25", "openaq_pm25", dict(zip(pm["sensor_id"], pm["name"])))):
        cube = np.full((len(stations), len(days), 24), -1, np.int16)
        for sensor, name in sensors.items():
            files = [pd.read_csv(f) for f in cache.glob(f"{folder}/sensor_{sensor}_*.csv.gz")]
            files = [f for f in files if len(f)]
            owner = sensor if column == "no2" else next((i for i in stations if names[i] == name), None)
            if owner not in stations or not files:
                continue
            d = pd.concat(files).drop_duplicates("date").sort_values("date")
            d = d[(d[column] > 0) & (d[column] <= (500 if column == "no2" else 900))]
            d = d[d.groupby((d[column] != d[column].shift()).cumsum())[column].transform("size") < STUCK_DAYS]  # a stuck sensor
            when = pd.to_datetime(d["date"])
            at = days.get_indexer(when.dt.normalize())
            cube[stations.index(owner), at[at >= 0], when.dt.hour[at >= 0]] = np.round(d[column][at >= 0] * 10)
        out[column] = cube
    np.savez_compressed(STORE, stations=stations, days=[str(d.date()) for d in days], **out)


@functools.lru_cache(maxsize=1)
def _store() -> tuple[list[int], list[str], dict[str, np.ndarray]]:
    with np.load(STORE) as z:
        ids, days, cubes = z["stations"].tolist(), z["days"].tolist(), {k: np.where(z[k] < 0, np.nan, z[k] / 10) for k in ("no2", "pm25")}
    latest = latest_dir() / "stations.csv"
    if latest.exists():  # the newest days: date, hour, sensor_id, no2, pm25; they only fill what the file above lacks
        new = pd.read_csv(latest)
        new = new[new["sensor_id"].isin(ids)]
        more = sorted(set(new["date"]) - set(days))
        days += more
        at = new["sensor_id"].map(ids.index), new["date"].map({d: i for i, d in enumerate(days)}), new["hour"]
        for k, old in cubes.items():
            cubes[k] = np.concatenate([old, np.full((len(ids), len(more), 24), np.nan)], axis=1)
            cubes[k][at] = np.where(np.isfinite(cubes[k][at]), cubes[k][at], new[k])
    return ids, days, cubes


@functools.lru_cache(maxsize=128)
def _pair(sensor_id: int, pollutant: str) -> tuple[np.ndarray, np.ndarray] | None:
    """(readings, the median of the other stations in the same hour), both [day, hour]"""
    ids, _, cubes = _store()
    if sensor_id not in ids:
        return None
    others = np.delete(cubes[pollutant], ids.index(sensor_id), axis=0)
    enough = np.isfinite(others).sum(axis=0) >= MIN_STATIONS
    city = np.full(enough.shape, np.nan)
    city[enough] = np.nanmedian(others[:, enough], axis=0)
    return cubes[pollutant][ids.index(sensor_id)], city


@functools.lru_cache(maxsize=1)
def pm25_days() -> pd.DataFrame:
    """Daily mean PM2.5 of every station and day with at least ``MIN_HOURS`` hours: sensor_id, station, date, value"""
    ids, days, cubes = _store()
    names = pd.read_csv(STATIONS_CSV).set_index("sensor_id")["name"]
    full = np.isfinite(cubes["pm25"]).sum(axis=2) >= MIN_HOURS
    rows = [(ids[i], names[ids[i]], days[d], float(np.nanmean(cubes["pm25"][i, d]))) for i, d in zip(*np.nonzero(full))]
    return pd.DataFrame(rows, columns=["sensor_id", "station", "date", "value"])


def day_mean(sensor_id: int, date: str, pollutant: str = "no2") -> float | None:
    """The average of one station day; for NO2 without the days of a stuck sensor."""
    if pollutant == "no2":
        return stored_day_mean(sensor_id, date)
    d = pm25_days()
    v = d.loc[(d["sensor_id"] == sensor_id) & (d["date"] == date), "value"]
    return float(v.iloc[0]) if len(v) else None


def estimated_hours(sensor_id: int, date: str) -> list[dict]:
    """Missing hours of a day on the line between the reading before and the reading after: [{"hour", "value", "error"}]."""
    ids, days, cubes = _store()
    if sensor_id not in ids or date not in days:
        return []
    around = [(datetime.fromisoformat(date) + timedelta(days=k)).date().isoformat() for k in (-1, 0, 1)]
    blank = np.full(24, np.nan)
    v = np.concatenate([cubes["no2"][ids.index(sensor_id), days.index(d)] if d in days else blank for d in around])
    known, out = np.flatnonzero(np.isfinite(v)), []
    for a, b in zip(known, known[1:]):
        if 1 <= b - a - 1 <= FILL_H:
            out += [{"hour": int(h - 24), "value": round(float(v[a] + (v[b] - v[a]) * (h - a) / (b - a))), "error": FILL_ERROR[int(b - a - 1)]}
                    for h in range(a + 1, b) if 24 <= h < 48]
    return out


def trend(sensor_id: int, date: str, last: int = 14) -> dict:
    """What one station measured: {"hours": 24 values of the day, Indian time, "days": [[date, average]] of the last days}; None = no reading.
    "estimated" holds the short gaps, see ``estimated_hours``; they are never part of an average."""
    ids, days, cubes = _store()
    if sensor_id not in ids or date not in days:
        return {"hours": [], "estimated": [], "days": []}
    hours = cubes["no2"][ids.index(sensor_id), days.index(date)]
    first = (datetime.fromisoformat(date) - timedelta(days=last - 1)).date().isoformat()
    recent = [(d, day_mean(sensor_id, d)) for d in days if first <= d <= date]
    return {"hours": [None if np.isnan(h) else round(float(h)) for h in hours], "estimated": estimated_hours(sensor_id, date),
            "days": [[d, None if v is None else round(v)] for d, v in recent]}


def readings_of(date: str, pollutant: str = "no2") -> list[dict]:
    """Every Mumbai station that measured that day: {"station", "lat", "lon", "value"}, for the circles on the map."""
    s = pd.read_csv(STATIONS_CSV)
    found = [(r, day_mean(int(r.sensor_id), date, pollutant)) for r in s[s["sensor_id"].isin(_store()[0])].itertuples()]
    return [{"station": r.name.split(",")[0], "lat": float(r.lat), "lon": float(r.lon), "value": round(v)} for r, v in found if v is not None]


def peak_of_day(sensor_id: int, date: str) -> dict | None:
    """The highest NO2 hour of one day: {"hour", "value", "city"}; None with fewer than ``MIN_HOURS`` readings."""
    days, pair = _store()[1], _pair(sensor_id, "no2")
    if pair is None or date not in days:
        return None
    own, city = (a[days.index(date)] for a in pair)
    if np.isfinite(own).sum() < MIN_HOURS or not np.isfinite(city[hour := int(np.nanargmax(own))]):
        return None
    return {"hour": hour, "value": float(own[hour]), "city": float(city[hour])}


@functools.lru_cache(maxsize=128)
def seasons(sensor_id: int, pollutant: str = "no2") -> list[dict]:
    """One entry a year with enough data, for November and December:
    {"year", "days", "mean", "city", "above": hours of the day (of 24) usually above the other stations, "from", "to": the highest
    ``WINDOW`` hours, "evening", "midday": usual gap to the other stations at 17-22 h and 11-16 h, "sunday": % against other days, "over": days above the PM2.5 limit}"""
    pair, out = _pair(sensor_id, pollutant), []
    if pair is None:
        return out
    days = pd.DatetimeIndex(_store()[1])
    for year in YEARS:
        own, city = (a[days.year == year] for a in pair)
        weekday = days[days.year == year].dayofweek
        full = np.isfinite(own).sum(axis=1) >= MIN_HOURS
        own, city, weekday = own[full], city[full], weekday[full]
        both = np.isfinite(own) & np.isfinite(city)
        if full.sum() < MIN_SEASON_DAYS or not (both.sum(axis=0) >= MIN_SEASON_DAYS // 2).sum() >= 20:
            continue
        gap = np.where(both, own - city, np.nan)
        usual = np.array([np.nanmedian(g) if np.isfinite(g).any() else np.nan for g in gap.T])
        by_hour = np.array([np.nanmean(o) if np.isfinite(o).any() else np.nan for o in own.T])
        around = [np.nanmean(np.take(by_hour, range(h, h + WINDOW), mode="wrap")) for h in range(24)]
        start, daily = int(np.argmax(around)), np.nanmean(own, axis=1)
        out.append({"year": year, "days": int(full.sum()), "mean": float(np.mean(own[both])), "city": float(np.mean(city[both])),
                    "above": int((usual > 0).sum()), "from": start, "to": (start + WINDOW) % 24,
                    "evening": float(np.nanmedian(gap[:, 17:22])), "midday": float(np.nanmedian(gap[:, 11:16])),
                    "sunday": float(daily[weekday == 6].mean() / daily[weekday != 6].mean() * 100 - 100) if (weekday == 6).any() else None,
                    "over": int((daily > PM25_LIMIT).sum())})
    return out


if __name__ == "__main__":
    build()
