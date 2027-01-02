"""Live forecast at the CPCB station nearest to a point (see ml_engine/forecasting/station_trees.py and station_convlstm.py)."""

import json
import logging
import math
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ml_engine.forecasting.hindcast_data import CITY_BBOX
from ml_engine.report.next_day import DAY_HOURS, LIMIT, MEASURED, day_means
from ml_engine.report.station_check import VERIFY_KM

log = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parents[2]
CACHE_S = 3600  # CPCB readings are hourly; one refresh costs up to 60 OpenAQ requests, whoever asks
RETRY_S = 300  # after a failed refresh
LIVE_DIR = BACKEND_DIR / "cache/live"  # survives a server restart
TIMEOUT_S = 180
SERVE_H = 12  # readings arrive 2 to 10 hours late: up to this age the stored answer is given at once while a refresh runs
EXAMPLE_H = 24  # older readings, and a forecast that has ended, are only a stored example
CITY_WIDTH_DEG = 0.2  # a wider area means the whole city, a narrower one a neighbourhood
MODELS = ("station_trees", "station_convlstm")  # best first (measured on unseen days); the next one is the backup
NAMES = {"no2": "NO₂", "pm25": "PM2.5", "pm10": "PM10", "so2": "SO₂", "o3": "O₃", "co": "CO"}
CITY_STATIONS = 8  # fewer do not stand for a city
CITY_MODEL = "XGBoost + LightGBM"  # the model that CITY_MISS was measured with, not its backup
# How far the city average was off on average (ug/m3), by hours after the readings: (our forecast, the usual level: the mean of that hour over the
# last seven days). Tested on October-December 2026, which the models had not seen, without stuck sensors. 24 h is left out: readings are late.
CITY_MISS = {
    ("mumbai", "no2"): {1: (0.8, 4.2), 2: (2.1, 4.3), 3: (2.7, 4.2), 6: (3.8, 4.4), 9: (3.8, 4.2), 12: (4.0, 4.4), 18: (4.2, 4.6)},
    ("delhi", "no2"): {1: (0.9, 7.7), 2: (2.8, 7.7), 3: (3.9, 7.8), 6: (5.7, 7.8), 9: (5.4, 7.3), 12: (6.1, 7.7), 18: (6.5, 7.5)},
    ("mumbai", "pm25"): {1: (2.4, 10.8), 2: (3.5, 10.1), 3: (4.7, 10.2), 6: (6.6, 10.8), 9: (8.0, 10.8), 12: (8.5, 11.0), 18: (8.7, 11.1)},
    ("delhi", "pm25"): {1: (4.7, 37.7), 2: (9.7, 36.9), 3: (14.0, 37.3), 6: (21.1, 37.5), 9: (23.6, 37.5), 12: (24.5, 38.1), 18: (27.6, 38.3)},
}
_failed: dict[tuple[str, str], float] = {}  # when the last refresh failed
_locks = {(city, pollutant): threading.Lock() for city in CITY_BBOX for pollutant in NAMES}  # one refresh at a time for each


def _age_h(result: dict) -> float:
    """Hours since the latest reading, which is in Indian time."""
    now = datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
    return (now - datetime.fromisoformat(result["latest_reading"])).total_seconds() / 3600


def _stored(path: Path) -> dict | None:
    """The last good answer, marked ``stored_example`` once it is too old to be called current."""
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    return {**result, "stored_example": True} if _age_h(result) > EXAMPLE_H else result


def _run_models(city: str, pollutant: str) -> str | None:
    """The answer of the first model that works, as JSON. In its own process: PyTorch's libomp and that of xgboost crash together on macOS."""
    for model in MODELS if pollutant == "no2" else MODELS[:1]:
        try:
            run = subprocess.run([sys.executable, "-m", f"ml_engine.forecasting.{model}", "predict", "--city", city,
                                  *(() if pollutant == "no2" else ("--pollutant", pollutant))],
                                 cwd=BACKEND_DIR, capture_output=True, text=True, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:  # the feed is too slow, and the backup model reads the same feed
            log.error("%s forecast for %s took more than %s s", model, city, TIMEOUT_S)
            return None
        if not run.returncode:
            return run.stdout.splitlines()[-1]
        log.error("%s forecast for %s failed (%s): %s", model, city, run.returncode, run.stderr[-2000:])
    return None


def _fresh(path: Path) -> bool:
    return path.exists() and time.time() - path.stat().st_mtime < CACHE_S


def _refresh(city: str, pollutant: str, path: Path, asked: float) -> None:
    """Replace the stored answer, or note the failure. The caller holds the lock; nothing to do if somebody tried since ``asked``."""
    if _fresh(path) or _failed.get((city, pollutant), 0) > asked:
        return
    try:
        answer = _run_models(city, pollutant)
        if answer:
            LIVE_DIR.mkdir(parents=True, exist_ok=True)
            new = path.with_suffix(".tmp")
            new.write_text(json.dumps(json.loads(answer)))
            new.replace(path)  # in one step: others read this file without waiting
            return
    except Exception:  # noqa: BLE001 - the last good answer still stands
        log.exception("Live refresh for %s failed", city)
    _failed[city, pollutant] = time.time()


def _refresh_behind(city: str, pollutant: str, path: Path, asked: float) -> None:
    try:
        _refresh(city, pollutant, path, asked)
    finally:
        _locks[city, pollutant].release()


def _city_forecast(city: str, pollutant: str = "no2") -> dict:
    """All stations of ``city``: readings, and for NO2 and PM2.5 the forecast. A stored answer that is still usable is given at once
    while one refresh runs; otherwise the request waits. Without a usable feed: the last good answer, marked ``stored_example``."""
    key, path, asked = (city, pollutant), LIVE_DIR / f"{city}_{pollutant}.json", time.time()
    stored = _stored(path)
    if stored and (_fresh(path) or asked - _failed.get(key, 0) < RETRY_S):
        return stored
    if stored and _age_h(stored) <= SERVE_H:
        if _locks[key].acquire(blocking=False):
            threading.Thread(target=_refresh_behind, args=(city, pollutant, path, asked), daemon=True).start()
        return stored
    with _locks[key]:
        _refresh(city, pollutant, path, asked)
    stored = _stored(path)
    if stored is None:
        raise RuntimeError("The live station forecast is not available right now.")
    return stored


def live_stations(pollutant: str = "no2") -> tuple[str, pd.DataFrame]:
    """(time of the latest reading, the Mumbai stations that report now: sensor_id, name, lat, lon, value, recent)"""
    result = _city_forecast("mumbai", pollutant)
    if result.get("stored_example"):
        raise RuntimeError("The latest CPCB readings are too old to be called live.")
    return result["latest_reading"], pd.DataFrame(result["stations"])


def covered_city(lat: float, lon: float) -> str | None:
    """The city with live station forecasts that contains the point."""
    return next((c for c, (w, s, e, n) in CITY_BBOX.items() if w <= lon <= e and s <= lat <= n), None)


def city_average(city: str, result: dict, pollutant: str = "no2") -> dict | None:
    """The average of all reporting stations, now and at the hours where its error is known: {"stations", "value",
    "horizons": [{"hours", "valid_at", "value", "miss", "miss_usual"}]}. None with too few stations or the backup model."""
    stations, known = result["stations"], CITY_MISS.get((city, pollutant))
    if not known or result.get("model") != CITY_MODEL or len(stations) < CITY_STATIONS:
        return None
    mean = lambda values: round(float(np.mean(values)), 1)  # noqa: E731
    return {"stations": len(stations), "value": mean([s["value"] for s in stations]),
            "horizons": [{"hours": h["hours"], "valid_at": h["valid_at"], "value": mean([s["horizons"][i]["value"] for s in stations]),
                          "miss": known[h["hours"]][0], "miss_usual": known[h["hours"]][1]}
                         for i, h in enumerate(stations[0]["horizons"]) if h["hours"] in known]}


def nearest_station_forecast(lat: float, lon: float, pollutant: str = "no2") -> dict:
    """Raises LookupError outside the cities the model was trained for."""
    city = covered_city(lat, lon)
    if city is None:
        raise LookupError(f"Live station forecasts cover {' and '.join(c.title() for c in CITY_BBOX)} only.")
    result = _city_forecast(city, pollutant) if pollutant != "no2" else _city_forecast(city)
    km = lambda s: math.hypot((s["lat"] - lat) * 110.57, (s["lon"] - lon) * 111.32 * math.cos(math.radians(lat)))  # noqa: E731
    station = min(result["stations"], key=km)
    return {**{k: v for k, v in result.items() if k != "stations"}, "city": city,
            "station": {**station, "distance_km": round(km(station), 1)},
            "city_average": city_average(city, result, pollutant),
            "within_2km": km(station) <= VERIFY_KM}  # the area is measured, so a drone goes elsewhere first


def _may_stay_high(city: str, past: np.ndarray) -> dict:
    """NO2 stations (index, average) above the limit over the last 24 h, how many could be judged, and how often this rule was right."""
    means = day_means(pd.DataFrame(past)).iloc[-1]
    return {"limit": LIMIT, "judged": int(means.notna().sum()), **MEASURED[city],
            "stations": [{"index": int(i), "mean": round(float(m), 1)} for i, m in means[means > LIMIT].items()]}


def _may_stay_high_lines(city: str, stations: list[dict], latest: datetime) -> list[str]:
    """The same warning in words, with its measured hit rate."""
    rule = _may_stay_high(city, np.array([s.get("recent", [None] * 24) for s in stations], dtype=float).T)
    if not rule["judged"]:
        return ["Too few CPCB readings for a high-NO₂ warning."]
    clock = lambda t: t.strftime("%d %b %H:%M")  # noqa: E731
    high = ", ".join(f"{_short(stations[s['index']]['name'])} ({s['mean']:.0f})" for s in sorted(rule["stations"], key=lambda s: -s["mean"]))
    return [f"**Warning:** NO₂ may stay high until {clock(latest + timedelta(hours=24))} at: {high}. These stations averaged above "
            f"{rule['limit']:.0f} µg/m³ in the 24 hours to {clock(latest)}." if high else
            f"No high-NO₂ warning: none of the {rule['judged']} station(s) with enough readings averaged above {rule['limit']:.0f} µg/m³ "
            f"in the 24 hours to {clock(latest)}. A new high day can still start.",
            f"This warning is a simple rule, not AI: in {city.title()}, {rule['period']}, {rule['right']}% of its warnings were right "
            f"and it caught {rule['found']}% of the high periods."]


def live_map(city: str, pollutant: str = "no2") -> dict:
    """The last 24 h of CPCB readings and, for NO2 and PM2.5, the next 24 h of the forecast, spread over a ~1 km grid
    (rows from north to south). Inverse-distance weights: the best of 36 variants at stations left out of the map."""
    result = _city_forecast(city, pollutant) if pollutant != "no2" else _city_forecast(city)
    stations = result["stations"]
    west, south, east, north = CITY_BBOX[city]
    kx = 111.32 * math.cos(math.radians((south + north) / 2))
    w, h = round((east - west) * kx), round((north - south) * 110.57)
    x, y = west + (np.arange(w) + 0.5) * (east - west) / w, north - (np.arange(h) + 0.5) * (north - south) / h
    lat, lon = (np.array([s[k] for s in stations]) for k in ("lat", "lon"))
    weights = 1 / (np.hypot((x[None, :, None] - lon) * kx, (y[:, None, None] - lat) * 110.57) + 0.5).reshape(w * h, -1)

    past = np.array([s["recent"] for s in stations], dtype=float).T  # hours x stations
    ahead = [[0, *(p["hours"] for p in s["horizons"])] for s in stations[:1]][0]
    future = np.array([[s["value"], *(p["value"] for p in s["horizons"])] for s in stations])
    hours = range(1, ahead[-1] + 1)
    series = np.vstack([past, *(np.array([np.interp(k, ahead, row) for row in future])[None] for k in hours)])
    latest = datetime.fromisoformat(result["latest_reading"])
    frames = []
    for i, values in enumerate(series):
        known = np.isfinite(values)
        if known.sum() < 3:
            continue
        field = np.where(known, values, 0) @ weights.T / (weights @ known)
        frames.append({"time": (latest + timedelta(hours=i - len(past) + 1)).isoformat(), "forecast": i >= len(past),
                       "values": field.round(1).tolist(), "stations": [round(v, 1) if np.isfinite(v) else None for v in values]})
    return {"city": city, "pollutant": pollutant, "bbox": [west, south, east, north], "width": w, "height": h,
            "latest_reading": result["latest_reading"], "model": result["model"], "units": result["units"],
            "accuracy": result["accuracy"], "stored_example": result.get("stored_example", False), "stations": [{k: s[k] for k in ("name", "lat", "lon")} for s in stations], "frames": frames,
            "may_stay_high": _may_stay_high(city, past) if pollutant == "no2" else None}


def _short(name: str) -> str:
    """"Sewri, Mumbai - BMC" -> "Sewri"."""
    return name.split(",")[0]


def _area_stations(bbox: tuple[float, float, float, float], pollutant: str) -> tuple[dict, list[dict], str]:
    """(nearest station's answer, the stations that stand for the area, their description)"""
    west, south, east, north = bbox
    near = nearest_station_forecast((south + north) / 2, (west + east) / 2, pollutant)
    if east - west <= CITY_WIDTH_DEG:
        return near, [near["station"]], (f"{_short(near['station']['name'])} CPCB station "
                                         f"({near['station']['distance_km']} km from the centre of the area)")
    stations = _city_forecast(near["city"], pollutant)["stations"]
    return near, stations, f"average of {len(stations)} CPCB stations in {near['city'].title()}"


def last_day(bbox: tuple[float, float, float, float], pollutant: str = "no2") -> dict | None:
    """The 24 hours up to the latest reading: averages per station with enough hours, the mean, the worst and best hour.
    None without a station that reported ``DAY_HOURS`` of them, or when the readings are only a stored example."""
    near, stations, where = _area_stations(bbox, pollutant)
    if near.get("stored_example"):  # not the last day any more
        return None
    hours = np.array([s.get("recent", [None] * 24) for s in stations], dtype=float)
    enough = np.isfinite(hours).sum(axis=1) >= DAY_HOURS
    if not enough.any():
        return None
    hours, names = hours[enough], [_short(s["name"]) for s, ok in zip(stations, enough) if ok]
    means = np.nanmean(hours, axis=1)
    latest = datetime.fromisoformat(near["latest_reading"])
    known = np.isfinite(hours).mean(axis=0) >= 0.5
    by_hour = {i: float(np.nanmean(hours[:, i])) for i in np.flatnonzero(known)}
    clock = lambda i: (latest + timedelta(hours=int(i) - hours.shape[1] + 1)).strftime("%H:%M")  # noqa: E731
    worst, best = max(by_hour, key=by_hour.get), min(by_hour, key=by_hour.get)
    return {"pollutant": pollutant, "until": latest.strftime("%d %b %H:%M"), "mean": round(float(means.mean()), 1),
            "stations": sorted(({"name": n, "mean": round(float(m), 1)} for n, m in zip(names, means)), key=lambda s: -s["mean"]),
            "worst": [clock(worst), round(by_hour[worst])], "best": [clock(best), round(by_hour[best])],
            "city": near["city"].title(), "nearest_km": near["station"]["distance_km"], "whole_city": len(stations) > 1}


def forecast_text(bbox: tuple[float, float, float, float], now: datetime, pollutant: str = "no2", until: str | None = None) -> tuple[str, str]:
    """(plain-language live forecast, trend) for an area: the city average for a city-wide ``bbox``, else its
    nearest station. Only hours still ahead of ``now`` (Indian time) are given; LookupError when there are none.
    It says so when it ends before or during the day asked about (``until``, YYYY-MM-DD)."""
    near, stations, where = _area_stations(bbox, pollutant)
    age = max(0, round((now - datetime.fromisoformat(near["latest_reading"])).total_seconds() / 3600))
    clock = lambda iso: datetime.fromisoformat(iso).strftime("%d %b %H:%M")  # noqa: E731
    mean = lambda values: sum(values) / len(values)  # noqa: E731
    current = mean([s["value"] for s in stations])
    if not near["station"]["horizons"]:
        return "\n".join([f"There is no forecast for {NAMES[pollutant]} yet, only CPCB readings, {where}:",
                          f"• {clock(near['latest_reading'])}: {current:.0f} µg/m³ (latest reading, {age} h old)"]), "unknown"
    ahead = [i for i, h in enumerate(near["station"]["horizons"]) if datetime.fromisoformat(h["valid_at"]) > now]
    if not ahead:
        raise LookupError(f"The latest CPCB readings are from {clock(near['latest_reading'])}, {age} h ago. That is too old for a live forecast.")
    values = [mean([s["horizons"][i]["value"] for s in stations]) for i in ahead]
    times = [near["station"]["horizons"][i] for i in ahead]
    lines = [f"{NAMES[pollutant]} forecast from CPCB readings, {where}:",
             f"• {clock(near['latest_reading'])}: {current:.0f} µg/m³ (latest reading, {age} h old)",
             *(f"• {clock(h['valid_at'])}: {v:.0f} µg/m³ expected" for h, v in zip(times, values))]
    end = datetime.fromisoformat(times[-1]["valid_at"])
    if until and until > str(now.date()) and until >= str(end.date()):
        day = datetime.fromisoformat(until).strftime("%d %b")
        lines.insert(0, f"**Note:** this forecast ends on {end:%d %b %H:%M}, {times[-1]['hours']} hours after the latest CPCB reading. "
                        + (f"It covers only part of {day}." if until == str(end.date()) else f"It does not reach {day}."))
    if len(values) > 1:
        peak = values.index(max(values))
        lines.append(f"Highest level expected: {values[peak]:.0f} µg/m³ at {clock(times[peak]['valid_at'])}.")
    if len(stations) > 1:
        top = sorted(stations, key=lambda s: -s["horizons"][ahead[-1]]["value"])[:3]
        lines.append(f"Highest expected at {clock(times[-1]['valid_at'])}: "
                     + ", ".join(f"{_short(s['name'])} ({s['horizons'][ahead[-1]]['value']:.0f})" for s in top) + ".")
    error = near["accuracy"]["rmse"][ahead[-1]]
    lines.append(f"Typical error for one station {times[-1]['hours']} h after its reading: ±{error:.0f} µg/m³.")
    whole = [h for h in (near["city_average"] or {"horizons": []})["horizons"] if datetime.fromisoformat(h["valid_at"]) > now] if len(stations) > 1 else []
    if whole:
        h = whole[-1]
        lines.append(f"Typical error for the city average {h['hours']} h after the readings: ±{h['miss']:.0f} µg/m³ (±{h['miss_usual']:.0f} if we took the usual level of that hour).")
    last = near["station"]["horizons"][ahead[-1]]
    if len(stations) == 1 and "low" in last and "inside_range" in near["accuracy"]:
        lines.append(f"Likely range at {clock(last['valid_at'])}: {last['low']:.0f} to {last['high']:.0f} µg/m³ "
                     f"({near['accuracy']['inside_range'][ahead[-1]]:.0%} of the readings on unseen days were inside such a range).")
    if near["accuracy"].get("weather"):
        lines.append("It also uses weather forecasts from [Open-Meteo](https://open-meteo.com/).")
    if pollutant == "no2":
        lines += _may_stay_high_lines(near["city"], stations, datetime.fromisoformat(near["latest_reading"]))
    change = values[-1] - current
    return "\n".join(lines), "rising" if change > 5 else "falling" if change < -5 else "stable"
