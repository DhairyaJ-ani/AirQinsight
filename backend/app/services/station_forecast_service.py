"""Live forecast at the CPCB station nearest to a point (see ml_engine/forecasting/station_trees.py and station_convlstm.py)."""

import json
import logging
import math
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from ml_engine.forecasting.hindcast_data import CITY_BBOX

log = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parents[2]
CACHE_S = 1800  # CPCB readings are hourly
TIMEOUT_S = 180
CITY_WIDTH_DEG = 0.2  # a wider area means the whole city, a narrower one a neighbourhood
MODELS = ("station_trees", "station_convlstm")  # best first (measured on unseen days); the next one is the backup
_cache: dict[str, tuple[float, dict]] = {}
_lock = threading.Lock()


def _city_forecast(city: str) -> dict:
    """All stations of ``city``. Runs in its own process: PyTorch's libomp and that of xgboost crash together on macOS."""
    with _lock:
        made, result = _cache.get(city, (0.0, None))
        if result is None or time.monotonic() - made > CACHE_S:
            for model in MODELS:
                run = subprocess.run([sys.executable, "-m", f"ml_engine.forecasting.{model}", "predict", "--city", city],
                                     cwd=BACKEND_DIR, capture_output=True, text=True, timeout=TIMEOUT_S)
                if not run.returncode:
                    break
                log.error("%s forecast for %s failed (%s): %s", model, city, run.returncode, run.stderr[-2000:])
            else:
                raise RuntimeError("The live station forecast is not available right now.")
            result = json.loads(run.stdout.splitlines()[-1])
            _cache[city] = (time.monotonic(), result)
        return result


def covered_city(lat: float, lon: float) -> str | None:
    """The city with live station forecasts that contains the point."""
    return next((c for c, (w, s, e, n) in CITY_BBOX.items() if w <= lon <= e and s <= lat <= n), None)


def nearest_station_forecast(lat: float, lon: float) -> dict:
    """Raises LookupError outside the cities the model was trained for."""
    city = covered_city(lat, lon)
    if city is None:
        raise LookupError(f"Live station forecasts cover {' and '.join(c.title() for c in CITY_BBOX)} only.")
    result = _city_forecast(city)
    km = lambda s: math.hypot((s["lat"] - lat) * 110.57, (s["lon"] - lon) * 111.32 * math.cos(math.radians(lat)))  # noqa: E731
    station = min(result["stations"], key=km)
    return {**{k: v for k, v in result.items() if k != "stations"}, "city": city,
            "station": {**station, "distance_km": round(km(station), 1)}}


def _short(name: str) -> str:
    """"Sewri, Mumbai - BMC" -> "Sewri"."""
    return name.split(",")[0]


def forecast_text(bbox: tuple[float, float, float, float], now: datetime) -> tuple[str, str]:
    """(plain-language live NO2 forecast, trend) for an area: the city average for a city-wide ``bbox``, else its
    nearest station. Only hours still ahead of ``now`` (Indian time) are given; LookupError when there are none."""
    west, south, east, north = bbox
    near = nearest_station_forecast((south + north) / 2, (west + east) / 2)
    stations, where = [near["station"]], f"{_short(near['station']['name'])} CPCB station ({near['station']['distance_km']} km from the centre of the area)"
    if east - west > CITY_WIDTH_DEG:
        stations = _city_forecast(near["city"])["stations"]
        where = f"average of {len(stations)} CPCB stations in {near['city'].title()}"
    ahead = [i for i, h in enumerate(near["station"]["horizons"]) if datetime.fromisoformat(h["valid_at"]) > now]
    if not ahead:
        raise LookupError("The latest CPCB readings are too old for a live forecast.")
    clock = lambda iso: datetime.fromisoformat(iso).strftime("%d %b %H:%M")  # noqa: E731
    mean = lambda values: sum(values) / len(values)  # noqa: E731
    current = mean([s["value"] for s in stations])
    values = [mean([s["horizons"][i]["value"] for s in stations]) for i in ahead]
    times = [near["station"]["horizons"][i] for i in ahead]
    lines = [f"Live NO₂ forecast ({near['model']} on CPCB readings), {where}:",
             f"• {clock(near['latest_reading'])}: {current:.0f} µg/m³ (latest reading)",
             *(f"• {clock(h['valid_at'])}: {v:.0f} µg/m³ expected" for h, v in zip(times, values))]
    if len(stations) > 1:
        top = sorted(stations, key=lambda s: -s["horizons"][ahead[-1]]["value"])[:3]
        lines.append(f"Highest expected at {clock(times[-1]['valid_at'])}: "
                     + ", ".join(f"{_short(s['name'])} ({s['horizons'][ahead[-1]]['value']:.0f})" for s in top) + ".")
    error = near["accuracy"]["rmse"][ahead[-1]]
    lines.append(f"Typical error for one station {times[-1]['hours']} h after its reading: ±{error:.0f} µg/m³.")
    last = near["station"]["horizons"][ahead[-1]]
    if len(stations) == 1 and "low" in last:
        lines.append(f"Likely range at {clock(last['valid_at'])}: {last['low']:.0f} to {last['high']:.0f} µg/m³ "
                     f"({near['accuracy']['inside_range'][ahead[-1]]:.0%} of the readings on unseen days were inside such a range).")
    change = values[-1] - current
    return "\n".join(lines), "rising" if change > 5 else "falling" if change < -5 else "stable"
