"""Places near a working CPCB station, so that a drone is only planned where nothing measures the air.

Station list: the NO2 sensors of the live forecast (Mumbai and Delhi), those that passed its quality checks.
"""

from __future__ import annotations

import functools
import logging
import math
from pathlib import Path

import pandas as pd

from ..env import offline

log = logging.getLogger(__name__)

STATIONS_CSV = Path(__file__).resolve().parents[1] / "pretrained" / "cpcb_no2_stations.csv"
DAILY_CSV = STATIONS_CSV.with_name("cpcb_no2_daily_2025.csv")  # daily means of these stations, Nov-Dec 2025 (the uploaded maps)
VERIFY_KM = 2.0  # stations this close still differ by ~20 ug/m3 on the same day, so this measures the area, not the exact spot; an urban background station stands for 0.5-4 km around it ("neighbourhood scale", US EPA 40 CFR 58 App. D)
MIN_HOURS = 12  # fewer hourly readings are no 24-hour average


@functools.lru_cache(maxsize=1)
def stations() -> pd.DataFrame:
    return pd.read_csv(STATIONS_CSV)


@functools.lru_cache(maxsize=1)
def _stored() -> dict[tuple[int, str], float]:
    d = pd.read_csv(DAILY_CSV)
    return dict(zip(zip(d["sensor_id"], d["date"]), d["no2"]))


def stored_day_mean(sensor_id: int, date: str) -> float | None:
    """The station's average on a day of the uploaded maps, without asking OpenAQ."""
    return _stored().get((sensor_id, date))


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
