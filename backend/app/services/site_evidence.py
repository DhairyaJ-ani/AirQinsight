"""What two years of daily maps say about one place: the checks behind the Analysis Agent's answer in the map popup.

Tested on the 130 cells of the Mumbai NO2 grid: the pattern of 21 Dec 2024 - 20 Dec 2025 against that of the year after.
Of the cells clearly inside a pattern (``CLEARLY`` or more from its limits) 96 % had it again, of those near a limit 54 %.
"""

from __future__ import annotations

import functools
import json
import math
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio

from app.services import upload_data
from app.services.pois_service import CACHE_DIR, _emitting

USUALLY = 0.65  # share of clear days that makes a pattern
CLEARLY = 0.05  # this far from the limits of a pattern, it is clear
HELD = {True: 96, False: 54}  # % of cells with a clear / a borderline pattern in the first year that kept it in the second
HISTORY = Path(__file__).resolve().parents[2] / "ml_engine" / "pretrained" / "no2_history_mumbai.npz"  # scripts/fetch_no2_history.py
CLEAR_PERCENT = 10  # smaller differences are within the noise of the map
REACH = 2  # cells around a place that count as its surroundings (~8 km)
MIN_DAYS = 20
MIN_WIND = 1.0  # m/s; weaker wind has no clear direction


@functools.lru_cache(maxsize=6)
def _days(pollutant: str) -> tuple[list[str], np.ndarray, rasterio.Affine]:
    """(dates, days x rows x columns as observed: cloudy cells are NaN, transform)"""
    dates, layers = upload_data.available_dates(pollutant), []
    for date in dates:
        with rasterio.open(upload_data.day_file(date, pollutant)) as src:
            layers.append(src.read(1).astype(float))
            transform = src.transform
    return dates, np.stack(layers), transform


@functools.lru_cache(maxsize=1)
def _history() -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """(dates, days x rows x columns of NO2, east wind, north wind) of two years on the grid of the uploaded maps"""
    with np.load(HISTORY) as z:
        return z["dates"].tolist(), z["no2"].astype(float), z["u10"], z["v10"]


@functools.lru_cache(maxsize=2)
def _mixing_height(period: Path) -> dict[str, float] | None:
    """Mean over the city on each day of one uploaded period (they differ in source, so they are not mixed); None
    without the stored model run."""
    _, stack, transform = _days("no2")
    y, x = upload_data.cell_centres(transform, stack.shape[1:])
    dates = [d for d in upload_data.available_dates() if upload_data.period_dir(d) == period]
    days = [upload_data._run_day("coarse_raw.nc", d, y, x) for d in dates]
    if any(d is None for d in days):
        return None
    return {d: float(day["blh"].mean()) for d, day in zip(dates, days)}


def _median(values: np.ndarray) -> float:
    known = values[np.isfinite(values)]
    return float(np.median(known)) if known.size else math.nan


def _percent(ratio: float) -> str:
    change = round((ratio - 1) * 100)
    return "the same as" if not change else f"{abs(change)}% {'above' if change > 0 else 'below'}"


@functools.lru_cache(maxsize=256)
def pattern(row: int, col: int) -> tuple[str | None, int, int]:
    """("above", "below" or "mixed", days above, clear days) of an NO2 cell against its surroundings."""
    stack = _history()[1]
    around = stack[:, max(0, row - REACH):row + REACH + 1, max(0, col - REACH):col + REACH + 1].reshape(len(stack), -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # fully cloudy days
        mean = np.nanmean(around, axis=1)
    usable = np.isfinite(stack[:, row, col]) & (np.isfinite(around).mean(axis=1) >= 0.6)
    days, above = int(usable.sum()), int((stack[usable, row, col] > mean[usable]).sum())
    if days < MIN_DAYS:
        return None, above, days
    return ("above" if above / days >= USUALLY else "below" if above / days <= 1 - USUALLY else "mixed"), above, days


def is_clear(above: int, days: int) -> bool:
    """Whether the share of days is well inside its pattern, not next to a limit."""
    return min(abs(above / days - USUALLY), abs(above / days - (1 - USUALLY))) >= CLEARLY


@functools.lru_cache(maxsize=1)
def _downwind() -> tuple[np.ndarray, np.ndarray]:
    """Per cell: windy clear days on which the air just downwind was dirtier than the air just upwind, and all such days."""
    _, stack, u10, v10 = _history()
    rows, cols = stack.shape[1:]
    more, days = np.zeros((rows, cols), int), np.zeros((rows, cols), int)
    for day, u, v in zip(stack, u10, v10):
        speed = math.hypot(u, v)
        if speed < MIN_WIND:
            continue
        dc, dr = round(float(u) / speed), -round(float(v) / speed)
        change = day[1 + dr:rows - 1 + dr, 1 + dc:cols - 1 + dc] - day[1 - dr:rows - 1 - dr, 1 - dc:cols - 1 - dc]
        days[1:-1, 1:-1] += np.isfinite(change)
        more[1:-1, 1:-1] += change > 0
    return more, days


def _wind_check(row: int, col: int, date: str) -> dict | None:
    """Does the air get dirtier across this cell more often than across a typical one?"""
    more, days = _downwind()
    if days[row, col] < MIN_DAYS:
        return None
    inner = days >= MIN_DAYS
    share, typical = more[row, col] / days[row, col], float(np.median(more[inner] / days[inner]))
    text = (f"Air just downwind was dirtier than air just upwind on {share:.0%} of {days[row, col]} windy, clear days; "
            f"at a typical place in the city it is {typical:.0%}. This is a weak clue on its own.")
    dates, _, u10, v10 = _history()
    if date in dates:
        u, v = float(u10[dates.index(date)]), float(v10[dates.index(date)])
        text += f" That day the wind came from {upload_data.compass((math.degrees(math.atan2(-u, -v)) + 360) % 360)} at {math.hypot(u, v):.1f} m/s."
    return {"name": "Wind", "text": text,
            "result": "supports" if share - typical >= 0.1 else "against" if share - typical <= -0.1 else "unclear"}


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
    heights = _mixing_height(upload_data.period_dir(date)) if pollutant == "no2" else None
    if heights is not None:
        height, usual = heights[date], _median(np.array(list(heights.values())))
        if (whole > 1.1 and height < 0.9 * usual) or (whole < 0.9 and height > 1.1 * usual):
            estimated = "an estimated " if date >= "2026-10" else ""  # GEOS-CF heights end in September 2026
            text += (f" Air mixed up to {estimated}{height:.0f} m, usually {usual:.0f} m: "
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
    """{"kind": the pattern, "clear": well inside it, "checks": [{name, result: supports | against | unclear, text}], "others": sites in the cell}"""
    if pollutant != "no2":
        return {"kind": None, "clear": False, "checks": [_day_check(row, col, date, value, pollutant)], "others": None}
    kind, above, days = pattern(row, col)
    month = lambda d: datetime.fromisoformat(d).strftime("%b %Y")  # noqa: E731
    checks = []
    if kind:
        checks.append({"name": "Pattern over two years",
                       "result": {"above": "supports", "below": "against", "mixed": "unclear"}[kind],
                       "text": f"Above its surroundings on {above} of {days} clear days between {month(_history()[0][0])} and {month(_history()[0][-1])}."})
    checks.append(_day_check(row, col, date, value, pollutant))
    wind = _wind_check(row, col, date)
    others = neighbours(row, col, name)
    if others:
        checks.append({"name": "Other sites in the same map cell", "result": "against",
                       "text": f"{len(others)} more mapped site{'s' if len(others) > 1 else ''} in this ~3.9 km cell: "
                               f"{', '.join(others[:3])}{' and others' if len(others) > 3 else ''}. The satellite sees their sum."})
    return {"kind": kind, "clear": bool(kind) and is_clear(above, days), "lean": "above" if 2 * above > days else "below",
            "checks": checks[:1] + ([wind] if wind else []) + checks[1:], "others": others}
