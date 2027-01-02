"""A researcher's starting point for one place and day: what the data can carry, why the reading was high or low, causes as
hypotheses with a test that could reject each, and what to do next. English only, like the research PDF."""

from __future__ import annotations

import csv
import io
import math
import zipfile
from datetime import datetime, timedelta
from urllib.parse import quote

import numpy as np
import pandas as pd

from app.agent import places
from app.agent.parser import CITY_BBOXES
from app.services import case_service, site_evidence, upload_data
from ml_engine.report import accuracy, station_check, station_hours
from ml_engine.report import references as ref

MIN_OTHERS = 5  # other stations needed to speak of the whole city
LASTING = 20  # ug/m3 above the other stations' usual level: high on most days, not only on this one
NOTABLE = 5  # ug/m3; a smaller departure from the usual level is not worth explaining
ESTIMATED_FROM = "2026-10-01"  # NASA GEOS-CF has no mixing height from here on, see DATASET_CARD.md
DEWEATHER = "weather normalisation"


def _measured(date: str) -> pd.DataFrame:
    """``accuracy.pairs()``; for a day after them, their last period goes on with the newer station days, which have no map value to compare."""
    d = accuracy.pairs()
    last = d["date"].max()
    if date <= last:
        return d
    s = station_check.stations().set_index("sensor_id")
    new = pd.DataFrame([{"sensor_id": i, "date": day, "cpcb_ugm3": v, "station": s.at[i, "name"], "lat": s.at[i, "lat"], "lon": s.at[i, "lon"]}
                        for (i, day), v in station_check._stored().items() if day > last and i in station_hours._store()[0]])
    d = pd.concat([d[d["period"] == d.loc[d["date"].idxmax(), "period"]], new]).assign(period=f"since November {last[:4]}")
    return d.sort_values(["sensor_id", "date"])


def _departure(sensor: int, date: str) -> dict | None:
    """How far a station and the rest of the city were from their own usual level (median of the same Nov-Dec period) on one day."""
    d = _measured(date)
    period = d.loc[d["date"] == date, "period"]
    if period.empty:
        return None
    d = d[d["period"] == period.iloc[0]]
    d = d.assign(usual=d.groupby("sensor_id")["cpcb_ugm3"].transform("median"), n=d.groupby("sensor_id")["cpcb_ugm3"].transform("size"))
    day = d[(d["date"] == date) & (d["n"] >= accuracy.MIN_DAYS)].set_index("sensor_id")
    others = day.drop(index=sensor, errors="ignore")
    if sensor not in day.index or len(others) < MIN_OTHERS:
        return None
    own = day.loc[sensor]
    return {"period": period.iloc[0], "value": float(own["cpcb_ugm3"]), "usual": float(own["usual"]), "days": int(own["n"]), "map": float(own["map_ugm3"]),
            "change": float(own["cpcb_ugm3"] - own["usual"]), "city": float((others["cpcb_ugm3"] - others["usual"]).median()), "others": len(others),
            "above": float(own["usual"] - others["usual"].median())}


def _weather(date: str) -> dict[str, tuple[float, int, int]]:
    """{"mixing", "wind": (value that day, stored days of the same period with a lower value, days)}"""
    out, period = {}, upload_data.period_dir(date)
    if heights := site_evidence._mixing_height(period):
        out["mixing"] = heights[date], sum(v < heights[date] for v in heights.values()), len(heights)
    dates, _, u, v = site_evidence._history()
    if date in dates:
        days = [i for i, d in enumerate(dates) if d[:4] == date[:4] and d[5:7] in ("11", "12")]
        speed = np.hypot(u, v)
        now = float(speed[dates.index(date)])
        if math.isfinite(now):
            out["wind"] = now, int((speed[days] < now).sum()), len(days)
    return out


def _focus(place: str, bbox: str, date: str) -> tuple[dict | None, bool]:
    """(the station the questions are about, whether it stands for the named neighbourhood): the nearest one, or the city's highest that day."""
    d = _measured(date)[lambda p: p["date"] == date]
    if place in places.PLACES:
        measured = [s for s in places.stations(place) if s["sensor_id"] in set(d["sensor_id"])]
        if not measured:
            return None, True
        row = d.set_index("sensor_id").loc[measured[0]["sensor_id"]]
        return {**measured[0], "lat": float(row["lat"]), "lon": float(row["lon"])}, True
    west, south, east, north = map(float, bbox.split(","))
    d = d[d["lon"].between(west, east) & d["lat"].between(south, north)]
    if d.empty:
        return None, False
    top = d.loc[d["cpcb_ugm3"].idxmax()]
    return {"sensor_id": int(top["sensor_id"]), "station": top["station"], "lat": float(top["lat"]), "lon": float(top["lon"]), "km": 0.0}, False


def _city_wide(dep: dict) -> bool:
    return dep["city"] * dep["change"] > 0 and abs(dep["city"]) >= abs(dep["change"]) / 2


def _weather_line(w: dict, estimated: bool) -> str:
    parts = []
    if "mixing" in w:
        value, lower, n = w["mixing"]
        parts.append(f"the mixing layer was about {value:.0f} m deep{' (our own estimate, as the source has no data for these months)' if estimated else ''} ({lower} of the {n} stored days were shallower)")
    if "wind" in w:
        value, lower, n = w["wind"]
        parts.append(f"the wind was {value:.1f} m/s ({lower} of {n} Nov-Dec days had weaker wind)")
    low = any(lower < n / 3 for _, lower, n in w.values())
    meaning = "A shallow layer or weak wind keeps the same emissions in less air." if low else "Neither was unusually low, so this weather does not explain a high value."
    return "- **Weather near 13:30:** " + " and ".join(parts) + f". {meaning} Evening and night hours are not covered, so get hourly weather for those." if parts else ""


def _hypotheses(station: dict, dep: dict | None, weather: dict, date: str) -> list[str]:
    """Each as: the claim, what our data says for and against it, and the result that would reject it."""
    rows = []
    trapped = [k for k, (_, lower, n) in weather.items() if lower < n / 3]
    if dep:
        for_it = f"the other {dep['others']} stations were {dep['city']:+.0f} µg/m³ from their usual level"
        weather_row = ("Weather raised the whole city", for_it + (", on a day with " + " and ".join({"mixing": "a shallow mixing layer", "wind": "weak wind"}[k] for k in trapped) if trapped else
                     ", but neither the wind nor the mixing layer was unusually low" if weather else ""),
                     f"build a {DEWEATHER} model on several years of hours ({_link('grange')}). If the day stays high after it, weather is not enough")
    years = station_hours.seasons(station["sensor_id"])
    if years:
        y = next((y for y in years if y["year"] == int(date[:4])), years[-1])
        sunday = f", and Sundays differed by {y['sunday']:+.0f}%" if y["sunday"] is not None else ""
        rows.append(("Traffic close to the station", f"in Nov-Dec {y['year']} it was {y['evening']:+.0f} µg/m³ against the typical station at 17-22 h and {y['midday']:+.0f} at 11-16 h{sunday}",
                     "compare hours and weekdays with confidence intervals, and NO₂ with CO. No evening peak and no weekday effect would speak against it"))
    sites, _ = case_service._sites(station["lat"], station["lon"])
    found = {e["id"]: e for e in site_evidence.contributions(station["lat"], station["lon"], date, sites)["sites"]}
    signs = [(s, found[s["id"]]) for s in sites if found.get(s["id"], {}).get("result") in ("supports", "possible") and found[s["id"]].get("percent")]
    emitters = [s["name"] for s in sites if case_service.flight_service.EMITTERS.search(s["name"])]
    if signs or emitters:
        evidence = "; ".join(f"satellite NO₂ here was {e['percent']:+d}% when the wind came from {s['name']} ({s['km']:.1f} km)" for s, e in signs[:3]) \
            or f"{', '.join(emitters[:3])} nearby on the map, but two years of satellite data show no clear wind signal from that side"
        rows.append(("A plant or other single source upwind", evidence,
                     f"draw a polar plot from hourly wind and NO₂, and compare SO₂ with NOₓ ({_link('openair')}). A high spot in no fixed direction would speak against it"))
    if len(years) == 2 and abs(years[0]["mean"] - years[0]["city"] - years[1]["mean"] + years[1]["city"]) >= 20:
        a, b = (y["mean"] - y["city"] for y in years)
        extra = f"its gap to the other stations moved from {a:+.0f} to {b:+.0f} µg/m³ in a year"
    else:
        extra = "our data shows no sign of it, but one reading cannot rule it out"
    rows.append(("The instrument, not the air", extra, "ask the station's operator for calibration and maintenance dates, and compare with the nearest stations hour by hour"))
    if dep:  # the likelier explanation first: a high day of one station alone is not weather
        rows.insert(0 if _city_wide(dep) and dep["above"] < LASTING else len(rows) - 1, weather_row)
    return [f"- **H{n}. {claim}.** What we see: {seen}. *How to test:* {test}." for n, (claim, seen, test) in enumerate(rows, start=1)]


def _link(key: str) -> str:
    _, authors, year, _, _, link, _ = ref.PAPERS[key]
    names = [n.strip().split(",")[0] for n in authors.split(".,")]
    who = names[0] if len(names) == 1 else " and ".join(names) if len(names) == 2 and "et al" not in authors else f"{names[0]} et al."
    return f"[{who} {year}]({link})"


def start(place: str, bbox: str, date: str) -> list[str]:
    """Markdown lines; empty without a stored map or station reading to start from."""
    measured = set(_measured(date)["date"])
    if date not in upload_data.available_dates():
        return []
    if date not in measured:  # the newest maps come before the readings
        return [f"**No CPCB station has a full day of readings stored for {date} yet**, so there is nothing measured to start from. The newest day with readings is {max(measured)}: ask about that one."] if date > max(measured) else []
    station, named = _focus(place, bbox, date)
    if station is None:
        return [f"**No CPCB station within {places.NEAR_KM:.0f} km of {place} reported on {date}.** There is only our estimate for it, so the first step is a place that was measured, or a measurement of your own."] if named else []
    dep, weather, score = _departure(station["sensor_id"], date), _weather(date), accuracy.score_of(date)
    where = station["station"].split(",")[0]
    lines = [f"**Station in focus:** {where}" + (f", {station['km']:.1f} km away" if named else ", the highest in the area that day"), "", "**Before you use these values**"]
    if dep:
        estimate = "Our map of this day has not been compared with the stations yet." if math.isnan(dep["map"]) else f"**Our map at the same spot:** {dep['map']:.0f}. Use the measured one."
        lines.append(f"- **Measured:** {dep['value']:.0f} µg/m³ (daily mean). {estimate}")
    lines += [f"- **Error of the map:** RMSE {score['rmse']} µg/m³, correlation between places {score['match_places']}. It cannot rank neighbourhoods.",
              f"- **What is missing:** only November and December of 2025 and 2026{' and the newest days' if date > accuracy.pairs()['date'].max() else ''}, so no annual or seasonal claim. The satellite passes once a day, near 13:30.", "", "**1. Why are these values coming?**"]
    if dep:
        kind = ("close to its usual level, so there is no unusual day to explain here" if abs(dep["change"]) < NOTABLE else
                "**mostly city-wide**: the other stations moved the same way" if _city_wide(dep) else
                "**mostly local**: the other stations did not move as much")
        lines.append(f"- **Against its usual level:** {dep['change']:+.0f} µg/m³ from its median of {dep['usual']:.0f} ({dep['days']} days, {dep['period']}). The {dep['others']} other stations: {dep['city']:+.0f}. That makes it {kind}.")
        if dep["above"] >= LASTING:
            lines.append(f"- **Its usual level is the bigger question:** {dep['above']:.0f} µg/m³ above the usual level of the other stations. Something near it lasts for weeks, so look beyond this one day.")
    if peak := station_hours.peak_of_day(station["sensor_id"], date):
        lines.append(f"- **Worst hour:** {peak['hour']:02d}:00 with {peak['value']:.0f} µg/m³; the typical station had {peak['city']:.0f}.")
    if line := _weather_line(weather, date >= ESTIMATED_FROM):
        lines.append(line)
    lines += ["", "**2. What could be the cause?** Hypotheses to test, not findings", *_hypotheses(station, dep, weather, date), "", "**3. What to do next**",
              "1. **Choose one hypothesis** and write down, before you look, which result would reject it.",
              f"2. **Get the data:** start with [our data for {where} (ZIP)](/api/v1/evidence/research?place={quote(place)}&date={date}): hourly NO₂ and PM2.5, wind and nearby sites. Then add hourly CO and SO₂ from [OpenAQ](https://openaq.org), and hourly wind and mixing height from [ERA5](https://cds.climate.copernicus.eu). Take more than one year.",
              f"3. **Look at hours, weekdays and wind direction first.** The free R package openair does all three ({_link('openair')}).",
              f"4. **Remove the weather** before you compare days or years ({_link('grange')}).",
              f"5. **Hold whole stations back** when you test any map or model, or it will look too good ({_link('ploton')}).",
              f"6. **To name sources with shares** you need more than this: an emission inventory ({_link('mangaraj')}) with a dispersion model, or chemical samples with a receptor model."]
    return lines


README = """AirQ Insight, research data for {station} (CPCB sensor {sensor} on OpenAQ), made for {place}, {date}

hourly.csv   November and December of 2025 and 2026 and any newer days stored here, Indian time. Empty = no valid reading.
             no2_ugm3, pm25_ugm3: this station. *_others_ugm3: median of the other Mumbai stations in the same hour
             (at least {least} of them). Readings of a sensor stuck on one value are left out.
days.csv     measured_ugm3: daily mean of the station. map_ugm3: our 250 m estimate at the same spot (not a measurement).
             wind_speed_ms and wind_from_deg: ERA5-Land over Mumbai around the satellite's passage (about 13:30), one value a day.
             mixing_height_m: mean over the city at the same hours, not evening or night; mixing_height_estimated = 1 from October 2026, when the source has no data.
sites.csv    Sites named on OpenStreetMap around the station. satellite_percent: how much higher satellite NO2 was with the wind
             from that side, two years of passages. It covers everything on that side, so it is not the site's share.

Limits: two seasons only, so no annual claims. The map's RMSE against stations is {rmse} ug/m3 and it cannot rank places.
For a polar plot use hourly wind (for example ERA5), not the daily wind in days.csv.

Sources and terms to check before you reuse the data: station readings from CPCB and state boards through OpenAQ; modified
Copernicus Sentinel-5P and ERA5 data; NASA GEOS-CF; OpenStreetMap contributors (ODbL). Our own map has no licence yet.
"""


def _csv(head: list[str], rows) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(head)
    writer.writerows([["" if isinstance(v, float) and math.isnan(v) else round(v, 1) if isinstance(v, float) else v for v in row] for row in rows])
    return out.getvalue()


def data_file(place: str, date: str) -> tuple[bytes, str]:
    """(ZIP with the data behind ``start``, the station's name); LookupError when there is none."""
    bbox = CITY_BBOXES["mumbai"]["bbox"] if place == "Mumbai" else places.area(place)["bbox"] if place in places.PLACES else None
    station = _focus(place, bbox, date)[0] if bbox else None
    if station is None:
        raise LookupError(f"No CPCB station near {place} reported on {date}")
    sensor = station["sensor_id"]
    stored = station_hours._store()[1]
    none = np.full((len(stored), 24), np.nan)
    (no2, no2_others), (pm, pm_others) = (station_hours._pair(sensor, p) or (none, none) for p in ("no2", "pm25"))
    hourly = ([(datetime.fromisoformat(d) + timedelta(hours=h)).strftime("%Y-%m-%d %H:%M"), *(float(a[i, h]) for a in (no2, no2_others, pm, pm_others))]
              for i, d in enumerate(stored) for h in range(24))
    pairs = pd.concat([accuracy.pairs(), _measured(max(stored))]).drop_duplicates(["sensor_id", "date"])[lambda d: d["sensor_id"] == sensor].sort_values("date")
    dates, _, u, v = site_evidence._history()
    at, heights = {d: i for i, d in enumerate(dates)}, {}
    for period in {upload_data.period_dir(d) for d in pairs["date"]}:
        heights |= site_evidence._mixing_height(period) or {}
    days = []
    for d, measured, estimate in zip(pairs["date"], pairs["cpcb_ugm3"], pairs["map_ugm3"]):
        east, north = (float(w[at[d]]) if d in at else math.nan for w in (u, v))
        days.append([d, float(measured), float(estimate), math.hypot(east, north), math.degrees(math.atan2(-east, -north)) % 360,
                     heights.get(d, math.nan), int(d >= ESTIMATED_FROM)])
    sites, _ = case_service._sites(station["lat"], station["lon"])
    found = {e["id"]: e for e in site_evidence.contributions(station["lat"], station["lon"], date, sites)["sites"]}
    near = ([s["name"], s["lat"], s["lon"], float(s["km"]), float(s["bearing"]), "" if found[s["id"]]["percent"] is None else found[s["id"]]["percent"], found[s["id"]]["label"]] for s in sites)
    near = [[n, f"{lat:.5f}", f"{lon:.5f}", *rest] for n, lat, lon, *rest in near]
    name, rmse = station["station"].split(",")[0], accuracy.score_of(date)["rmse"]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.txt", README.format(station=name, sensor=sensor, place=place, date=date, least=station_hours.MIN_STATIONS, rmse=rmse))
        z.writestr("hourly.csv", _csv(["time_ist", "no2_ugm3", "no2_others_ugm3", "pm25_ugm3", "pm25_others_ugm3"], hourly))
        z.writestr("days.csv", _csv(["date", "measured_ugm3", "map_ugm3", "wind_speed_ms", "wind_from_deg", "mixing_height_m", "mixing_height_estimated"], days))
        z.writestr("sites.csv", _csv(["name", "lat", "lon", "km", "bearing_deg", "satellite_percent", "finding"], near))
    return buffer.getvalue(), name
