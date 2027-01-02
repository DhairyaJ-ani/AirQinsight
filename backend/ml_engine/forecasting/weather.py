"""Weather forecasts for the PM2.5 forecast at stations, from Open-Meteo (CC BY 4.0: wherever they are used, name and link the source).

Only forecasts that were already published when ours is made: the run from the day before for the next 12 hours, the one from two days before
for later hours. Training and live use ask for the same runs.
"""

from __future__ import annotations

import http.client
import json
import urllib.request

import numpy as np
import pandas as pd

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
POINT = {"delhi": (28.63, 77.20)}  # cities where the weather lowered the error on unseen days; Mumbai's did not pass
NAMES = ("wind_speed_10m", "wind_direction_10m", "temperature_2m", "relative_humidity_2m", "precipitation")
AHEAD_H = 24


def table_of(hourly: dict) -> pd.DataFrame:
    """Local hour ending x 12 columns: wind to the east and north, wind speed, temperature, humidity, rain, from the run of 1 and of 2 days before."""
    raw = pd.DataFrame(hourly)
    index = pd.to_datetime(raw.pop("time")) + pd.Timedelta(hours=1)  # Open-Meteo's 00:00 holds for 00:30 in India, the middle of the hour ending 01:00
    columns = []
    for day in (1, 2):
        speed, direction, *rest = (raw[f"{n}_previous_day{day}"].to_numpy(float) for n in NAMES)
        angle = np.radians(direction)
        columns += [-speed * np.sin(angle), -speed * np.cos(angle), speed, *rest]
    return pd.DataFrame(np.stack(columns, 1), pd.DatetimeIndex(index))


def fetch(city: str, start: str, end: str, timeout: float = 8) -> pd.DataFrame:
    lat, lon = POINT[city]
    url = (f"{URL}?latitude={lat}&longitude={lon}&start_date={start}&end_date={end}&models=icon_seamless&wind_speed_unit=ms&timezone=Asia%2FKolkata"
           "&hourly=" + ",".join(f"{n}_previous_day{day}" for day in (1, 2) for n in NAMES))
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "aq-research-client"}), timeout=timeout) as reply:
        return table_of(json.load(reply)["hourly"])


def live(city: str, now: pd.Timestamp) -> pd.DataFrame | None:
    """None when the service fails or an hour is missing: the forecast then uses the readings alone, never a filled-in value."""
    try:
        table = fetch(city, str((now - pd.Timedelta(days=12)).date()), str((now + pd.Timedelta(days=2)).date()))
    except (OSError, ValueError, KeyError, http.client.HTTPException):
        return None
    hour = now.floor("h")
    past, later = pd.date_range(hour - pd.Timedelta(days=11), hour + pd.Timedelta(hours=12), freq="h"), pd.date_range(hour, periods=AHEAD_H + 1, freq="h")
    whole = table.reindex(past).notna().all(axis=None) and table.reindex(later)[table.columns[6:]].notna().all(axis=None)
    return table if whole else None


def weather_of(table: pd.DataFrame, hours: pd.DatetimeIndex) -> np.ndarray:
    """(2, hours + AHEAD_H, 6)"""
    hours = hours.append(pd.date_range(hours[-1], periods=AHEAD_H + 1, freq="h")[1:])
    return table.reindex(hours).to_numpy(float).reshape(len(hours), 2, 6).swapaxes(0, 1)


def features(weather: np.ndarray, at: np.ndarray, horizon: int) -> np.ndarray:
    """(len(at), 30): the weather at the target hour and on the way there, against now, yesterday and the last seven days."""
    run = weather[0 if horizon <= 12 else 1]
    then = run[at + horizon]
    way = np.mean([run[at + i] for i in range(1, horizon + 1)], 0)
    yesterday = np.mean([run[at + i - 24] for i in range(1, horizon + 1)], 0)
    week = np.mean([run[at + horizon - 24 * d] for d in range(1, 8)], 0)
    return np.concatenate([then, then - run[at], way, then - week, way - yesterday], 1).astype(np.float32)
