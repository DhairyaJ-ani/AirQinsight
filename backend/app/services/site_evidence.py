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
import xarray as xr

from app.services import upload_data
from app.services.pois_service import CACHE_DIR, _emitting
from ml_engine.report.texts import DRIVER
from ml_engine.service import _files_run_dir

USUALLY = 0.65  # share of clear days that makes a pattern
CLEARLY = 0.05  # this far from the limits of a pattern, it is clear
HELD = {True: 96, False: 54}  # % of cells with a clear / a borderline pattern in the first year that kept it in the second
HISTORY = Path(__file__).resolve().parents[2] / "ml_engine" / "pretrained" / "no2_history_mumbai.npz"  # scripts/fetch_no2_history.py
CLEAR_PERCENT = 10  # smaller differences are within the noise of the map
REACH = 2  # cells around a place that count as its surroundings (~8 km)
MIN_DAYS = 20
MIN_WIND = 1.0  # m/s; weaker wind has no clear direction
SECTOR = 45  # degrees to each side that count as "from there"
MIN_SECTOR_DAYS = 15
RARE = 0.1  # share of windy days below which a side is seldom upwind
SAME_SIDE = 30  # sites this close in direction cannot be told apart
CELL_KM = 3.9
LOCAL_DRIVERS = ("roads", "urban", "population", "power_plants")  # what stands on the ground; the rest is the air above and the weather
WIDER = {"en": "City air and weather", "hi": "शहर की हवा और मौसम", "mr": "शहराची हवा आणि हवामान"}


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


@functools.lru_cache(maxsize=8)  # more than there are periods: with fewer, every request worked them all out again
def _mixing_height(period: Path) -> dict[str, float] | None:
    """Mean over the city on each day of one uploaded period (they differ in source, so they are not mixed); None
    without the stored model run."""
    _, stack, transform = _days("no2")
    y, x = upload_data.cell_centres(transform, stack.shape[1:])
    dates = [d for d in upload_data.available_dates() if upload_data.period_dir(d) == period]
    if len(dates) < MIN_DAYS:
        return None
    path = _files_run_dir(period) / "coarse_raw.nc"
    if not path.exists():
        return None
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        heights = ds["blh"].sel(y=y, x=x, method="nearest").load()
    stored = dict(zip(heights.time.dt.strftime("%Y-%m-%d").values.tolist(), heights.values))
    return {d: float(np.nanmean(stored[d])) for d in dates} if stored.keys() >= set(dates) else None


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


@functools.lru_cache(maxsize=1)
def _relative() -> np.ndarray:
    """NO2 of each cell / the city's median that day / the cell's usual ratio in that season: 1 = as usual. Without the
    city's level and the season, what is left can be compared between wind directions. NaN on days less than 60 % clear."""
    dates, stack, *_ = _history()
    seasons = np.array([int(d[5:7]) % 12 // 3 for d in dates])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # fully cloudy days
        city = np.nanmedian(stack.reshape(len(stack), -1), axis=1)
        city[np.isfinite(stack).mean(axis=(1, 2)) < 0.6] = np.nan
        out = stack / city[:, None, None]
        for season in np.unique(seasons):
            out[seasons == season] /= np.nanmedian(out[seasons == season], axis=0)
    return out


def wind_effect(row: int, col: int, bearing: float, days: np.ndarray | None = None, least: int = MIN_SECTOR_DAYS) -> dict:
    """{"from_there", "windy": clear windy days with the wind from ``bearing`` (+- 45 deg) and in total, "percent": how much
    higher NO2 in this cell was on them than on the other windy days, "sure": difference of at least two standard errors};
    percent is None with fewer than ``least`` days on either side. ``days``: only these (to test one year on another)."""
    _, _, u, v = _history()
    speed, came_from = np.hypot(u, v), np.degrees(np.arctan2(-u, -v)) % 360
    here = _relative()[:, row, col]
    usable = np.isfinite(here) & (speed >= MIN_WIND)
    if days is not None:
        usable &= days
    sector = np.abs((came_from - bearing + 180) % 360 - 180) <= SECTOR
    there, other = here[usable & sector], here[usable & ~sector]
    out = {"from_there": len(there), "windy": int(usable.sum()), "percent": None, "sure": False}
    if min(len(there), len(other)) >= least:
        gap, error = there.mean() - other.mean(), math.hypot(there.std(ddof=1) / len(there) ** 0.5, other.std(ddof=1) / len(other) ** 0.5)
        out.update(percent=round(gap / other.mean() * 100), sure=bool(abs(gap) >= 2 * error))
    return out


def _apart(lat: float, lon: float, lat2: float, lon2: float) -> tuple[float, float]:
    """(km, bearing in degrees) from the first point to the second"""
    north, east = (lat2 - lat) * 111.2, (lon2 - lon) * 111.2 * math.cos(math.radians(lat))
    return math.hypot(north, east), math.degrees(math.atan2(east, north)) % 360


def driver_rows(drivers: list[dict], language: str = "en") -> list[dict]:
    """[{"label", "ugm3"}]: what moves the 250 m estimate of a cell from the model's average, largest first."""
    rows = [{"label": DRIVER[language][d["key"]], "ugm3": round(d["shap"], 1)} for d in drivers if d["key"] in LOCAL_DRIVERS]
    wider = sum(d["shap"] for d in drivers if d["key"] not in LOCAL_DRIVERS)
    return sorted([{"label": WIDER[language], "ugm3": round(wider, 1)}, *rows], key=lambda r: -r["ugm3"])


def cell_drivers(lat: float, lon: float, date: str, language: str = "en") -> dict | None:
    """The downscaled ground-level NO2 of the 250 m cell at a point and what moves it: {"value", "average", "drivers"}; None without a map."""
    from app.services.simulator_service import _find_run
    from ml_engine.xai.surface_shap import explain_hotspots

    try:
        run_dir, day = _find_run(date, (lon - 0.01, lat - 0.01, lon + 0.01, lat + 0.01))
        explained = explain_hotspots(run_dir, day, points=((lat, lon),))
    except LookupError:
        return None
    cell = next((h for h in explained["hotspots"] if h["point"] == 0), None)
    return cell and {"value": cell["value"], "average": explained["base_value"], "drivers": driver_rows(cell["drivers"], language)}


AT_STATION_KM = 0.3  # about one cell of the 250 m map: the station measures this spot itself


def limit_check(lat: float, lon: float, date: str, estimate: float | None) -> dict:
    """``_station_check``, but readings that were uploaded for this very spot and day come before a station further away and
    before the map. Below ``MIN_HOURS`` hours they are shown, but the 24-hour limit stays with the station."""
    from app.services import street_readings

    official = _station_check(lat, lon, date, estimate)
    if official["station"] and official["station"]["km"] <= AT_STATION_KM:
        return official
    spots = [(_apart(lat, lon, s["lat"], s["lon"])[0], s) for s in street_readings.readings_of(date)]
    km, spot = min(spots, key=lambda s: s[0], default=(math.inf, None))
    if km > AT_STATION_KM:
        return official
    station = {"name": spot["station"], "km": round(km, 1), "value": spot["value"], "hours": spot["by_hour"], "estimated": [], "days": [], "uploaded": True}
    said = f"Uploaded readings at this spot: {spot['value']} µg/m³ on average over {spot['hours']} hour{'' if spot['hours'] == 1 else 's'} that day. "
    if street_readings.whole_day(spot):
        return {"status": "over" if spot["value"] > 80 else "within", "station": station,
                "text": said + "India's 24-hour limit is 80. They are not from an official station."}
    return {"status": official["status"], "station": station,
            "text": said + "That is too short for the 24-hour limit. " + _station_check(lat, lon, date, None)["text"]}


def _station_check(lat: float, lon: float, date: str, estimate: float | None) -> dict:
    """Was India's 24-hour NO2 limit kept at a point that day? {"status": over | within | unconfirmed, "text",
    "station": the deciding station's {"name", "km", "value", "hours", "days"} or None}.
    Only a CPCB station within ``VERIFY_KM`` decides: the map misses high readings, so it never clears a place."""
    from ml_engine.report.station_check import VERIFY_KM, nearest, stored_day_mean
    from ml_engine.report.station_hours import trend

    station = nearest(lat, lon, date)
    value = stored_day_mean(station["sensor_id"], date)
    here = station["km"] <= AT_STATION_KM
    where = f"{station['station']}{'' if here else f', {station['km']} km away,'} measured {value:.0f} µg/m³ on average that day" if value is not None else None
    if where and station["km"] <= VERIFY_KM:
        measured = {"name": station["station"], "km": station["km"], "value": round(value), **trend(station["sensor_id"], date)}  # rounded once, so the number and the text agree
        if value > 80:
            return {"status": "over", "station": measured, "text": f"{where}. India's 24-hour limit is 80."}
        return {"status": "within", "station": measured, "text": f"{where}. India's 24-hour limit is 80; the WHO guideline is 25{' and was exceeded' if value > 25 else ''}."
                                                                     + ("" if here else " This spot can differ: stations 1-2 km apart often disagree by more than 20.")}
    text = f"No usable CPCB reading within {VERIFY_KM:.0f} km that day. "
    if estimate is not None:
        text += (f"Our 250 m map estimates {estimate:.0f} µg/m³, {'above' if estimate > 80 else 'below'} the limit of 80, "
                 + ("but only a station can confirm it. " if estimate > 80 else "but it misses high readings, so it cannot clear this place. "))
    return {"status": "unconfirmed", "station": None, "text": text + (f"Nearest reading: {where}." if where else "")}


def contributions(lat: float, lon: float, date: str, sites: list[dict]) -> dict:
    """Does the air at a point get dirtier when the wind comes from each site ({id, name, lat, lon})?
    {"headline", "day", "sites": [{id, result: supports | possible | against | unclear, percent, label, text}], "limits"}.
    Not a share: the satellite sees everything in a direction together, traffic and homes included."""
    _, stack, transform = _days("no2")
    col, row = (math.floor(v) for v in ~transform * (lon, lat))
    if not (0 <= row < stack.shape[1] and 0 <= col < stack.shape[2]):
        raise LookupError("The two years of NO2 maps cover Mumbai only")
    placed = [{**s, "km": km, "bearing": b} for s in sites for km, b in [_apart(lat, lon, s["lat"], s["lon"])]]
    total_days = len(_history()[0])
    first = np.arange(total_days) < total_days // 2
    out = []
    for s in placed:
        c, r = (math.floor(v) for v in ~transform * (s["lon"], s["lat"]))
        if s["km"] < CELL_KM or (r, c) == (row, col):
            out.append({"id": s["id"], "result": "unclear", "percent": None, "label": "Too close to tell",
                        "text": f"It is within one ~{CELL_KM} km map cell of this point, so the satellite cannot separate the two."})
            continue
        effect, side = wind_effect(row, col, s["bearing"]), upload_data.compass(s["bearing"])
        n, total, percent = effect["from_there"], effect["windy"], effect["percent"]
        rare = total >= 10 * MIN_SECTOR_DAYS and n < RARE * total
        if percent is None or rare:
            out.append({"id": s["id"], "result": "against" if rare else "unclear", "percent": None,
                        "label": "Rarely upwind" if rare else "Too few days",
                        "text": f"The wind came from its side ({side}) on only {n} of {total} windy, clear days, so its air seldom "
                                "reaches this point around 13:30, when the satellite passes."
                                + (f" On those few days NO\u2082 here was {abs(percent)}% {'higher' if percent > 0 else 'lower'}." if percent else "") if rare else
                                f"Too few clear days to compare: {n} of {total} with the wind from its side ({side})."})
            continue
        text = (f"With the wind from its side ({side}, {n} of {total} windy days) NO\u2082 here was {abs(percent)}% "
                f"{'higher' if percent >= 0 else 'lower'} than on the other windy days.")
        years = [wind_effect(row, col, s["bearing"], half, MIN_SECTOR_DAYS // 2)["percent"] for half in (first, ~first)]
        if not effect["sure"] or abs(percent) < CLEAR_PERCENT:
            result, label = "unclear", "No clear sign"
            text += " That is within the noise."
        elif any(p is None or p * (1 if percent > 0 else -1) < CLEAR_PERCENT for p in years):
            result, label = "unclear", "Not confirmed"
            text += " It does not show in each of the two years on its own, so it may be chance."
        elif percent < 0:
            result, label = "against", "Cleaner air from there"
        else:
            inside = 0 <= r < stack.shape[1] and 0 <= c < stack.shape[2]
            kind, above, clear = pattern(r, c) if inside else (None, 0, 0)
            result, label = ("supports", "Strong sign") if kind == "above" else ("possible", "Weak sign")
            text += " Both years show it."
            if kind:
                text += (f" The site's own cell is dirtier than its surroundings on {above} of {clear} clear days"
                         + (", so a source is likely there." if kind == "above" else ", so the site itself does not stand out."))
        near = [o["name"] for o in placed if o is not s and o["km"] >= CELL_KM
                and abs((o["bearing"] - s["bearing"] + 180) % 360 - 180) <= SAME_SIDE]
        if near and result in ("supports", "possible"):
            text += f" Same side as {', '.join(near[:2])}{' and others' if len(near) > 2 else ''}: their effects cannot be separated."
        out.append({"id": s["id"], "result": result, "percent": percent, "label": label, "text": text})
    names = {s["id"]: s["name"] for s in sites}
    order = {"supports": 0, "possible": 1, "unclear": 2, "against": 3}
    km = {s["id"]: s["km"] for s in placed}
    out.sort(key=lambda o: (order[o["result"]], -(o["percent"] or 0), km[o["id"]]))
    signs = [o for o in out if o["result"] in ("supports", "possible")]
    if signs:
        likely = [names[o["id"]] for o in signs if o["result"] == "supports"]
        headline = (f"NO\u2082 here is up to {max(o['percent'] for o in signs)}% higher when the wind comes from the side of the listed sites. "
                    + (f"Strongest signs: {', '.join(likely[:3])}." if likely else "No single site stands out, and city traffic lies on the same side."))
    else:
        headline = "Two years of maps and wind show no clear sign that a listed site raises the NO\u2082 here."
    cell = cell_drivers(lat, lon, date)
    return {"headline": headline, "day": _that_day(date, placed), "sites": out,
            "cell": cell, "limit": limit_check(lat, lon, date, cell and cell["value"]),
            "limits": "Not shares of the pollution: each % covers everything on that side, traffic and homes included. "
                      "Based on satellite passes around 13:30; nights, when the wind often turns, are not covered."}


def _that_day(date: str, placed: list[dict]) -> str | None:
    """Which sites the wind blew from on the day shown."""
    dates, _, u10, v10 = _history()
    if date not in dates:
        return None
    u, v = float(u10[dates.index(date)]), float(v10[dates.index(date)])
    speed, came_from = math.hypot(u, v), math.degrees(math.atan2(-u, -v)) % 360
    if speed < MIN_WIND:
        return f"That day: almost no wind ({speed:.1f} m/s), so pollution stayed close to where it was emitted and no side can be named."
    upwind = [s["name"] for s in placed if abs((s["bearing"] - came_from + 180) % 360 - 180) <= SECTOR]
    return (f"That day: wind from {upload_data.compass(came_from)} at {speed:.1f} m/s. "
            + (f"Upwind of here: {', '.join(upwind[:3])}{' and others' if len(upwind) > 3 else ''}." if upwind else "None of the listed sites was upwind."))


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


def mapped_sites(row: int, col: int) -> list[dict] | None:
    """[{"name", "lat", "lon"}]: the mapped sites in a cell, from the areas already loaded; None when this one was not loaded."""
    _, stack, transform = _days("no2")
    west, north = transform * (col, row)
    east, south = transform * (col + 1, row + 1)
    for path in CACHE_DIR.glob("*.json"):
        area = json.loads(path.read_text())
        w, s, e, n = area["bbox"]
        if w <= west and s <= south and e >= east and n >= north:
            return [{"name": p["name"], "lat": p["coordinates"][0], "lon": p["coordinates"][1]} for p in _emitting(area["points"])
                    if south <= p["coordinates"][0] < north and west <= p["coordinates"][1] < east]
    return None


def neighbours(row: int, col: int, name: str) -> list[str] | None:
    """The names of the other mapped sites in the same cell; None when the area was not loaded."""
    sites = mapped_sites(row, col)
    return None if sites is None else sorted({s["name"] for s in sites} - {name})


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
