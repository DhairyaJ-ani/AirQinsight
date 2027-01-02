"""Places near a working CPCB station, so that a drone is only planned where nothing measures the air.

Station list: the NO2 sensors of the live forecast (Mumbai and Delhi), those that passed its quality checks.
"""

from __future__ import annotations

import functools
import logging
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..env import offline

log = logging.getLogger(__name__)

STATIONS_CSV = Path(__file__).resolve().parents[1] / "pretrained" / "cpcb_no2_stations.csv"
DAILY_CSVS = [STATIONS_CSV.with_name(f"cpcb_no2_daily_{year}.csv") for year in (2025, 2026)]  # daily means of these stations on the days of the uploaded maps
UNUSED_CSV = STATIONS_CSV.with_name("cpcb_no2_unused.csv")  # Mumbai stations whose daily NO2 does not follow the others (correlation with their median < 0.3); why: "stuck" on one value, or "odd"
VERIFY_KM = 2.0  # stations this close still differ by ~20 ug/m3 on the same day, so this measures the area, not the exact spot; an urban background station stands for 0.5-4 km around it ("neighbourhood scale", US EPA 40 CFR 58 App. D)
STUCK_DAYS = 5  # the same average this many days running is a stuck sensor, not air
STUCK_RANGE = 1.0  # ug/m3; daily averages of real air vary more than this within five days
MIN_HOURS = 12  # fewer hourly readings are no 24-hour average


def latest_dir() -> Path:
    """What ``app.services.latest_days`` fetched after the bundled days; its folder may not exist."""
    return Path(os.environ.get("LATEST_DATA_DIR") or Path(__file__).resolve().parents[2] / "data/latest")


@functools.lru_cache(maxsize=1)
def stations() -> pd.DataFrame:
    return pd.read_csv(STATIONS_CSV)


def _flat(d: pd.DataFrame) -> pd.Series:
    """Days inside any run of ``STUCK_DAYS`` readings that stay within ``STUCK_RANGE``."""
    def one(v: pd.Series) -> pd.Series:
        r = v.rolling(STUCK_DAYS)
        ends = ((r.max() - r.min()) < STUCK_RANGE).astype(int)
        return ends[::-1].rolling(STUCK_DAYS, min_periods=1).max()[::-1].astype(bool)
    return d.groupby("sensor_id")["no2"].transform(one).astype(bool)


def readings(*paths: Path) -> pd.DataFrame:
    """One period's daily station averages, without the days on which a sensor was stuck. A later file adds the days that the first ones lack."""
    d = pd.concat(map(pd.read_csv, paths)).drop_duplicates(["sensor_id", "date"]).sort_values(["sensor_id", "date"])
    d = d[~_flat(d)]
    same = (d["no2"] != d.groupby("sensor_id")["no2"].shift()).cumsum()
    return d[d.groupby(same)["no2"].transform("size") < STUCK_DAYS]


@functools.lru_cache(maxsize=1)
def _stored() -> dict[tuple[int, str], float]:
    latest = latest_dir() / "stations_no2_daily.csv"
    last = (DAILY_CSVS[-1], latest) if latest.exists() else DAILY_CSVS[-1:]
    d = pd.concat([*map(readings, DAILY_CSVS[:-1]), readings(*last)])
    return dict(zip(zip(d["sensor_id"], d["date"]), d["no2"]))


def stored_day_mean(sensor_id: int, date: str) -> float | None:
    """The station's average on a day of the uploaded maps, without asking OpenAQ."""
    return _stored().get((sensor_id, date))


def measured(date: str, bbox: tuple[float, float, float, float]) -> list[tuple[str, float]]:
    """(station, average that day) of the CPCB stations in the area or within ``VERIFY_KM`` of it, highest first."""
    west, south, east, north = bbox
    pad = VERIFY_KM / 110.57
    s = stations()
    s = s[s["lon"].between(west - pad, east + pad) & s["lat"].between(south - pad, north + pad)]
    found = [(name.split(",")[0], stored_day_mean(int(i), date)) for i, name in zip(s["sensor_id"], s["name"])]
    return sorted(((n, v) for n, v in found if v is not None), key=lambda f: -f[1])


def city(station: str) -> str:
    """"Kopripada-Vashi" -> "Navi Mumbai": the city in the full name of a station."""
    full = next((n for n in stations()["name"] if n.split(",")[0] == station), "")
    return full.partition(", ")[2].split(" - ")[0]


def unused_near(name: str, lat: float, lon: float, km: float) -> dict | None:
    """The nearest station of a place whose NO2 readings are not used: {"station", "km", "why"}."""
    s = pd.read_csv(UNUSED_CSV)
    found = near_place(name, lat, lon, km, s)
    return {**found[0], "why": s.set_index("sensor_id")["why"][found[0]["sensor_id"]]} if found else None


def near_place(name: str, lat: float, lon: float, km: float, among: pd.DataFrame | None = None) -> list[dict]:
    """Every station within ``km`` of a place or named after it, nearest first (two stations of one place can disagree)."""
    s = stations() if among is None else among
    away = np.hypot((s["lat"] - lat) * 110.57, (s["lon"] - lon) * 111.32 * math.cos(math.radians(lat)))
    s = s.assign(km=away.round(1))[(away <= km) | s["name"].str.startswith(name + ",")].sort_values("km")
    return [{"sensor_id": int(r.sensor_id), "station": r.name_, "km": r.km} for r in s.rename(columns={"name": "name_"}).itertuples()]


def nearest(lat: float, lon: float, date: str | None = None) -> dict:
    """The nearest station; with ``date``, the nearest one that has a stored average for that day (if any has)."""
    s = stations()
    if date:
        measured = s[[(i, date) in _stored() for i in s["sensor_id"]]]
        s = measured if len(measured) else s
    km = ((s["lat"] - lat) * 110.57) ** 2 + ((s["lon"] - lon) * 111.32 * math.cos(math.radians(lat))) ** 2
    row = s.loc[km.idxmin()]
    return {"sensor_id": int(row["sensor_id"]), "station": row["name"].split(",")[0], "lat": float(row["lat"]),
            "lon": float(row["lon"]), "km": round(math.sqrt(km.min()), 1)}


@functools.lru_cache(maxsize=256)
def _day_mean(sensor_id: int, date: str) -> float | None:
    from ..ingestion.openaq import OpenAQClient, _fetch_hours_range

    client = OpenAQClient()
    client.get = functools.partial(client.get, retries=1)  # a report must not wait for a slow service
    before = str((pd.Timestamp(date) - pd.Timedelta(days=1)).date())  # the request is in UTC, the day is Indian
    hours = _fetch_hours_range(client, sensor_id, before, date)
    hours = hours[hours["date"].str.startswith(date) & (hours["no2"] > 0) & (hours["no2"] <= 500)]
    return round(float(hours["no2"].mean()), 1) if len(hours) >= MIN_HOURS else None


def split(targets: list[dict], date: str) -> tuple[list[dict], list[dict]]:
    """(targets that need a drone, checks for those within VERIFY_KM of a station). ``reading`` is the station's
    average that day in ug/m3, None when it cannot be had."""
    drone, checks = [], []
    for t in targets:
        found = nearest(t["lat"], t["lon"])
        if found["km"] > VERIFY_KM:
            drone.append(t)
            continue
        reading = stored_day_mean(found["sensor_id"], date)
        if reading is None and not offline():
            try:
                reading = _day_mean(found["sensor_id"], date)
            except Exception as exc:  # noqa: BLE001 - the check is still useful without the reading
                log.warning("No CPCB reading for %s on %s: %s", found["station"], date, exc)
        checks.append({**found, "near": t["near"], "model": round(float(t["value"]), 1), "reading": reading})
    return drone, checks
