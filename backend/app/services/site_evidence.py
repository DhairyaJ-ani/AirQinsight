"""What two months of daily maps say about one place: the checks behind the Analysis Agent's answer in the map popup.

Tested on the 130 cells of the Nov-Dec 2025 NO2 maps: of the cells usually above their surroundings in November 84 %
were so again in December, of those usually below 88 %, of the mixed ones 56 %; none of the first two switched sides.
"""

from __future__ import annotations

import functools
import json
import math
import warnings

import numpy as np
import rasterio

from app.services import upload_data
from app.services.pois_service import CACHE_DIR, _emitting

USUALLY = 0.65  # share of clear days that makes a pattern
HELD = {"above": 84, "below": 88, "mixed": 56}  # % of cells whose November pattern came back in December
CLEAR_PERCENT = 10  # smaller differences are within the noise of the map
REACH = 2  # cells around a place that count as its surroundings (~8 km)
MIN_DAYS = 20
MIN_WIND = 1.0  # m/s; weaker wind has no clear direction


@functools.lru_cache(maxsize=6)
def _days(pollutant: str) -> tuple[list[str], np.ndarray, rasterio.Affine]:
    """(dates, days x rows x columns as observed: cloudy cells are NaN, transform)"""
    dates, layers = upload_data.available_dates(pollutant), []
    for date in dates:
        with rasterio.open(next(upload_data.data_dir(pollutant).glob(f"*{date}.tif"))) as src:
            layers.append(src.read(1).astype(float))
            transform = src.transform
    return dates, np.stack(layers), transform


@functools.lru_cache(maxsize=1)
def _weather() -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(east wind, north wind, mixing height) of each day over the city; None without the stored model run."""
    dates, stack, transform = _days("no2")
    y, x = upload_data.cell_centres(transform, stack.shape[1:])
    days = [upload_data._run_day("coarse_raw.nc", d, y, x) for d in dates]
    if any(d is None for d in days):
        return None
    return tuple(np.array([float(d[k].mean()) for d in days]) for k in ("u10", "v10", "blh"))


def _median(values: np.ndarray) -> float:
    known = values[np.isfinite(values)]
    return float(np.median(known)) if known.size else math.nan


def _percent(ratio: float) -> str:
    change = round((ratio - 1) * 100)
    return "the same as" if not change else f"{abs(change)}% {'above' if change > 0 else 'below'}"


def pattern(row: int, col: int) -> tuple[str | None, int, int]:
    """("above", "below" or "mixed", days above, clear days) of an NO2 cell against its surroundings."""
    _, stack, _ = _days("no2")
    around = stack[:, max(0, row - REACH):row + REACH + 1, max(0, col - REACH):col + REACH + 1].reshape(len(stack), -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # fully cloudy days
        mean = np.nanmean(around, axis=1)
    usable = np.isfinite(stack[:, row, col]) & (np.isfinite(around).mean(axis=1) >= 0.6)
    days, above = int(usable.sum()), int((stack[usable, row, col] > mean[usable]).sum())
    if days < MIN_DAYS:
        return None, above, days
    return ("above" if above / days >= USUALLY else "below" if above / days <= 1 - USUALLY else "mixed"), above, days


def _wind_check(row: int, col: int, date: str) -> dict | None:
    """Is the air just downwind of the cell dirtier than the air just upwind, over all clear days with wind?"""
    weather = _weather()
    if weather is None:
        return None
    dates, stack, _ = _days("no2")
    more = days = 0
    for t, (u, v) in enumerate(zip(weather[0], weather[1])):
        speed = math.hypot(u, v)
        if speed < MIN_WIND:
            continue
        dc, dr = round(u / speed), -round(v / speed)
        down, up = (row + dr, col + dc), (row - dr, col - dc)
        if all(0 <= r < stack.shape[1] and 0 <= c < stack.shape[2] for r, c in (down, up)):
            change = stack[t][down] - stack[t][up]
            if math.isfinite(change):
                days, more = days + 1, more + (change > 0)
    if days < MIN_DAYS:
        return None
    u, v = (weather[i][dates.index(date)] for i in (0, 1))
    today = upload_data.compass((math.degrees(math.atan2(-u, -v)) + 360) % 360)
    share = more / days
    return {"name": "Wind", "result": "supports" if share >= USUALLY else "against" if share <= 1 - USUALLY else "unclear",
            "text": f"Air just downwind was dirtier than air just upwind on {more} of {days} windy, clear days. "
                    f"That day the wind came from {today} at {math.hypot(u, v):.1f} m/s. This is a weak clue on its own."}


def _day_check(row: int, col: int, date: str, value: float, pollutant: str) -> dict:
    """Was it the place or the whole city that was high that day?"""
    dates, stack, transform = _days(pollutant)
    city = np.array([_median(day) for day in stack])
    filled, _, _ = upload_data.read_day(date, pollutant)
    here = value / _median(stack[:, row, col])
    whole = _median(filled) / _median(city)
    extra = (here - whole) * 100
    text = f"The value here was {_percent(here)} its usual level; the whole map was {_percent(whole)} its own."
    if abs(extra) < CLEAR_PERCENT:
        text += " The place moved with the city, so the day's weather explains it, not one site."
    weather = _weather() if pollutant == "no2" else None
    if weather is not None:
        height, usual = weather[2][dates.index(date)], _median(weather[2])
        if (whole > 1.1 and height < 0.9 * usual) or (whole < 0.9 and height > 1.1 * usual):
            text += (f" Air mixed up to {height:.0f} m, usually {usual:.0f} m: "
                     + ("a low ceiling traps pollution." if whole > 1 else "a high ceiling thins pollution."))
    return {"name": "That day against its usual level", "text": text,
            "result": "supports" if extra >= CLEAR_PERCENT else "against" if whole > 1.1 or extra <= -CLEAR_PERCENT else "unclear"}


def neighbours(row: int, col: int, name: str) -> list[str] | None:
    """Other mapped sites in the same cell, from the areas already loaded; None when this one was not loaded."""
    _, stack, transform = _days("no2")
    west, north = transform * (col, row)
    east, south = transform * (col + 1, row + 1)
    for path in CACHE_DIR.glob("*.json"):
        area = json.loads(path.read_text())
        w, s, e, n = area["bbox"]
        if w <= west and s <= south and e >= east and n >= north:
            return sorted({p["name"] for p in _emitting(area["points"])
                           if south <= p["coordinates"][0] < north and west <= p["coordinates"][1] < east} - {name})
    return None


def assess(row: int, col: int, date: str, value: float, pollutant: str, name: str) -> dict:
    """{"kind": the pattern, "checks": [{name, result: supports | against | unclear, text}], "others": sites in the cell}"""
    if pollutant != "no2":
        return {"kind": None, "checks": [_day_check(row, col, date, value, pollutant)], "others": None}
    kind, above, days = pattern(row, col)
    checks = []
    if kind:
        checks.append({"name": "Pattern over two months",
                       "result": {"above": "supports", "below": "against", "mixed": "unclear"}[kind],
                       "text": f"Above its surroundings on {above} of {days} clear days in Nov–Dec 2025."})
    checks.append(_day_check(row, col, date, value, pollutant))
    wind = _wind_check(row, col, date)
    others = neighbours(row, col, name)
    if others:
        checks.append({"name": "Other sites in the same map cell", "result": "against",
                       "text": f"{len(others)} more mapped site{'s' if len(others) > 1 else ''} in this ~3.9 km cell: "
                               f"{', '.join(others[:3])}{' and others' if len(others) > 3 else ''}. The satellite sees their sum."})
    return {"kind": kind, "checks": checks[:1] + ([wind] if wind else []) + checks[1:], "others": others}
