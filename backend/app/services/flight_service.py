"""Flight checks for the Drone Mission Agent: where a flight adds something, and wind, battery and airspace there."""

from __future__ import annotations

import functools
import logging
import math
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from app.services import site_evidence, upload_data
from ml_engine.report.analysis import NAAQS_24H
from ml_engine.report.flightplan import DRONE, RED_KM, in_red_zone, plan
from ml_engine.report.station_check import VERIFY_KM, measured, nearest

log = logging.getLogger(__name__)

WIND_TIMEOUT_S = 12
TARGETS = 3
MUMBAI = (72.77, 18.88, 73.12, 19.32)
APART_KM = 5.0  # between two targets: neighbouring cells show the same plume
BESIDE_KM = 6.0  # to a restricted site: warn, because its closed area is not in our data
NO_FLY = re.compile(r"atomic|nuclear|naval|navy|military|army|air force|defence|ordnance", re.IGNORECASE)  # never proposed
EMITTERS = re.compile(r"power|thermal|refiner|petro|chemical|fertili|steel|cement", re.IGNORECASE)  # named first
UNNAMED = ("Industrial site", "Power plant")
_POOL = ThreadPoolExecutor(1)
POLICE = "City police can also ban drones for weeks at a time: ask them for the orders in force before any flight."


@functools.lru_cache(maxsize=16)
def _wind(lat: float, lon: float, hour: str) -> tuple[float, float]:
    """(m/s, degrees it comes from) at 10 m from the newest NOAA GFS run; ``hour`` keeps the answer for one hour."""
    import ee

    from ml_engine.ingestion import gee

    gee.initialize(interactive=False)
    now = datetime.fromisoformat(hour).timestamp() * 1000
    runs = ee.ImageCollection("NOAA/GFS0P25").filterDate(ee.Date(now).advance(-2, "day"), ee.Date(now).advance(1, "hour"))
    newest = runs.filter(ee.Filter.eq("system:time_start", runs.aggregate_max("system:time_start")))
    image = ee.Image(newest.map(lambda i: i.set("gap", ee.Number(i.get("forecast_time")).subtract(now).abs())).sort("gap").first())
    bands = ["u_component_of_wind_10m_above_ground", "v_component_of_wind_10m_above_ground"]
    got = image.select(bands).reduceRegion(ee.Reducer.first(), ee.Geometry.Point([lon, lat]), 27830).getInfo()
    u, v = (float(got[b]) for b in bands)
    return math.hypot(u, v), (math.degrees(math.atan2(-u, -v)) + 360) % 360


def wind_now(lat: float, lon: float) -> tuple[float, float] | None:
    """The forecast wind for this hour, or None when it cannot be had in time."""
    # on the pool's thread the chat's guard does not apply: the wind is a safety check, and the one new reading the chat may ask Earth Engine for
    hour = datetime.now(UTC).replace(minute=0, second=0, microsecond=0).isoformat()
    try:
        return _POOL.submit(_wind, round(lat, 1), round(lon, 1), hour).result(WIND_TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001 - a flight check without wind says so
        log.warning("No wind forecast for the flight check: %r", exc)
        return None


def _aim(row: int, col: int) -> dict | None:
    """The mapped site a flight to this cell goes to, {"name", "lat", "lon", "closed"}: a restricted one first (then no flight is
    proposed), a known emitter, any named one, an unnamed one. None without a mapped site: the cell's centre can lie in the sea."""
    sites = [{**s, "closed": bool(NO_FLY.search(s["name"]))} for s in site_evidence.mapped_sites(row, col) or []]
    if not sites:
        return None
    site = min(sites, key=lambda s: (not s["closed"], s["name"] in UNNAMED, not EMITTERS.search(s["name"]), s["name"]))
    return {**site, "name": f"{site['lat']:.3f}°N {site['lon']:.3f}°E"} if site["name"] in UNNAMED else site


@functools.lru_cache(maxsize=1)
def best_target() -> dict | None:
    """The mapped Mumbai site most in need of a flight: in a cell usually above its surroundings, no CPCB station within
    ``VERIFY_KM``, outside the airports' no-drone zones, highest usual NO2."""
    stack = site_evidence._history()[1]
    found = []
    for row in range(stack.shape[1]):
        for col in range(stack.shape[2]):
            kind, above, days = site_evidence.pattern(row, col)
            site = _aim(row, col) if kind == "above" else None
            if site is None or site["closed"] or in_red_zone(site):
                continue
            station = nearest(site["lat"], site["lon"])
            if station["km"] > VERIFY_KM:
                found.append((site_evidence._median(stack[:, row, col]), {
                    "lat": site["lat"], "lon": site["lon"], "near": site["name"], "above": above, "days": days,
                    "station": station["station"], "km": station["km"]}))
    return max(found, key=lambda f: f[0])[1] if found else None


def _km(a: dict, b: dict) -> float:
    return site_evidence._apart(a["lat"], a["lon"], b["lat"], b["lon"])[0]


@functools.lru_cache(maxsize=1)
def _closed_sites() -> list[dict]:
    """Every restricted site on the map, {"near", "lat", "lon"}: a flight in one neighbourhood can be close to one in the next."""
    _, rows, cols = site_evidence._history()[1].shape
    sites = {s["name"]: {"near": s["name"], "lat": s["lat"], "lon": s["lon"]} for r in range(rows) for c in range(cols)
             for s in site_evidence.mapped_sites(r, c) or [] if NO_FLY.search(s["name"])}
    return list(sites.values())


def day_targets(date: str, area: tuple[float, float, float, float]) -> dict:
    """Where a flight would have added most on a past day in ``area`` (west, south, east, north): {"targets", "no_fly", "red"}.

    A place qualifies when it is usually above its surroundings (two years), was seen by the satellite that day above the
    city's median, and has a mapped site with no CPCB reading that day within ``VERIFY_KM``: the flight goes to that site. Highest first, ``APART_KM`` apart.
    LookupError on a day or in a city without stored maps."""
    if date not in upload_data.available_dates() or not upload_data.covers(area):
        raise LookupError(f"No stored map of this area for {date}")
    values, transform, _ = upload_data.read_day(date)
    cloudy, city = upload_data.cloudy("no2", date), float(site_evidence._median(values.ravel()))
    y, x = upload_data.cell_centres(transform, values.shape)
    west, south, east, north = area
    half_lon, half_lat = abs(transform.a) / 2, abs(transform.e) / 2
    if east - west < 2 * half_lon and north - south < 2 * half_lat:  # a neighbourhood: the map cell it lies in
        lon, lat = (west + east) / 2, (south + north) / 2
        west, south, east, north = lon - half_lon, lat - half_lat, lon + half_lon, lat + half_lat
    found = []
    for row, lat in enumerate(map(float, y)):
        for col, lon in enumerate(map(float, x)):
            if cloudy[row, col] or values[row, col] <= city or not (west <= lon <= east and south <= lat <= north):
                continue
            kind, above, days = site_evidence.pattern(row, col)
            site = _aim(row, col) if kind == "above" else None
            if site is None:
                continue
            station = nearest(site["lat"], site["lon"], date)
            if station["km"] > VERIFY_KM:
                found.append({"lat": site["lat"], "lon": site["lon"], "near": site["name"], "closed": site["closed"], "value": float(values[row, col]), "percent": round((values[row, col] / city - 1) * 100),
                              "above": above, "days": days, "station": station["station"], "km": station["km"]})
    targets, no_fly, red = [], [], []
    for f in sorted(found, key=lambda f: -f["value"]):
        if f["closed"]:
            no_fly.append(f)
            continue
        chosen = red if in_red_zone(f) else targets
        if len(chosen) < TARGETS and all(_km(f, t) >= APART_KM for t in chosen):
            chosen.append(f)
    for t in targets:
        beside = sorted((c for c in _closed_sites() if _km(t, c) < BESIDE_KM), key=lambda c: _km(t, c))
        t["beside"] = beside[0]["near"] if beside else None
        t["avoid"] = [(c["lat"], c["lon"]) for c in beside]
    return {"targets": targets, "no_fly": [c["near"] for c in no_fly], "red": red}


def day_mission(date: str, area: tuple[float, float, float, float], place: str) -> dict:
    """The answer to "where was a drone needed that day": {"lines", "plans", "targets", "closed", "red"}, with the wind of that day."""
    found = day_targets(date, area)
    day = datetime.fromisoformat(date).strftime("%d %b %Y")
    lines, plans = [], []
    if found["targets"]:
        lines.append(f"On {day} a drone flight would have added most at {len(found['targets'])} place(s) in {place}. Each is usually dirtier than its "
                     f"surroundings, was above the city's median that day, and had no CPCB reading within {VERIFY_KM:.0f} km.")
    elif found["red"] or found["no_fly"]:
        lines.append(f"On {day} no drone flight can be suggested in {place}: every place that met the conditions is closed to drones.")
    else:
        lines.append(f"On {day} no place in {place} met all three conditions for a flight: usually dirtier than its surroundings, above the "
                     f"city's median that day in a clear satellite view, and no CPCB reading within {VERIFY_KM:.0f} km.")
    for i, t in enumerate(found["targets"], start=1):
        wind = upload_data.era5_wind(date, [t["lat"]], [t["lon"]])
        u, v = (float(w.ravel()[0]) for w in wind) if wind else (0.0, 0.0)
        speed, came_from = math.hypot(u, v), math.degrees(math.atan2(-u, -v)) % 360
        flight = plan(t, speed, came_from)
        plans.append(flight)
        used = flight["relocation"] or flight
        ok = checks([flight], speed if wind else None, None)
        lines.append(f"{i}. Around {t['near']} ({t['lat']:.3f}°N, {t['lon']:.3f}°E): {t['percent']}% above the city's median in the satellite view; dirtier than its "
                     f"surroundings on {t['above']} of {t['days']} clear days; nearest reading: {t['station']}, {t['km']} km away.")
        lines.append((f"Flight {i}: {used['total_time_min']:.0f} minutes, {used['battery']['remaining_pct']}% battery left with that day's wind ({speed:.1f} m/s). "
                      if wind else f"Flight {i}: that day's wind is not stored, so the battery is not checked. ")
                     + ("" if not flight["relocation"] else f"Launch from {used['distance_km']:.1g} km away. ")
                     + (f"Airport rule: stay below {used['airspace']['max_agl_m']} m." if ok["airspace_ok"]
                        else f"An airport's edge is about {used['airspace']['distance_km']} km away: air traffic control must allow it."))
        if t["beside"]:
            used["issues"].append("restricted")
            used["decision"] = "conditional" if used["decision"] == "go" else used["decision"]
            lines.append(f"Flight {i} is close to a restricted site ({t['beside']}): the Digital Sky map may close this area too, so ask before planning it.")
    if found["red"]:
        lines.append(f"Left out although it also met the conditions, because a flight would come within {RED_KM} km of an airport, where only the Central Government can allow drones: "
                     f"{', '.join(t['near'] for t in found['red'])}. Measure there from the ground.")
    if found["no_fly"]:
        lines.append(f"Left out although it also met the conditions, because it is a restricted site: {', '.join(dict.fromkeys(found['no_fly']))}.")
    high = [f"{name} ({value:.0f})" for name, value in measured(date, area) if value > NAAQS_24H]
    if high:
        lines.append(f"Above the 80 µg/m³ limit at CPCB stations that day: {', '.join(high)}. The level there is already measured, so look for the source on the ground.")
    if found["targets"]:
        lines.append("The names are landmarks, not proven sources: one satellite cell is about 3.9 km wide, so a flight has to find the exact spot. Before flying, check the wind, the visibility and the "
                     "no-fly zones on the Digital Sky map.")
        lines.append(POLICE)
    return {"lines": lines, "plans": plans, "targets": found["targets"], "closed": bool(found["red"] or found["no_fly"]), "red": bool(found["red"])}


@functools.lru_cache(maxsize=1)
def simulator_targets() -> dict:
    """{"date", "targets"} for the drone page: the places of the newest stored day with a possible flight, each with its launch point."""
    for date in reversed(upload_data.available_dates()):
        mission = day_mission(date, MUMBAI, "Mumbai")
        if not mission["plans"]:
            continue
        found = []
        for target, flight in zip(mission["targets"], mission["plans"], strict=True):
            used = flight["relocation"] or flight
            air = used["airspace"]
            found.append({"id": f"{target['lat']:.4f},{target['lon']:.4f}", "name": target["near"], "lat": target["lat"], "lng": target["lon"],
                          "launch": {"lat": used["home"]["lat"], "lng": used["home"]["lon"]}, "radius": used["survey"]["orbit_radius_m"],
                          "percent": target["percent"], "station": target["station"], "km": target["km"],
                          "permission": ("Air traffic control must allow it" if air["zone"] == "yellow" else f"Stay below {air['max_agl_m']} m")
                          + (f". Close to a restricted site ({target['beside']}): check the Digital Sky map" if target["beside"] else "")})
        return {"date": date, "targets": found}
    return {"date": None, "targets": []}


def checks(plans: list[dict], wind_ms: float | None, haze: dict | None) -> dict:
    """{vlos_ok, airspace_ok, battery_ok, weather_ok}; None where there was nothing to check."""
    plans = [p.get("relocation") or p for p in plans]  # out of battery range: the plan from the forward launch point
    visibility = ((haze or {}).get("latest") or {}).get("class")
    return {
        "vlos_ok": visibility in ("clear", "light") if visibility else None,
        # "yellow": 5-8 km from an airport's edge, air traffic control must agree; "red": nearer, only the Central Government
        "airspace_ok": all(p["airspace"]["zone"] not in ("yellow", "red") for p in plans) if plans else None,
        "battery_ok": all(p["battery"]["remaining_pct"] >= DRONE["reserve"] * 100 for p in plans) if plans else None,
        "weather_ok": wind_ms <= DRONE["max_wind_ms"] if wind_ms is not None else None,
    }


def check_flight(lat: float, lon: float, near: str) -> dict:
    """The flight plan to a place with the wind of this hour: {checks, status, lines, plan}."""
    wind = wind_now(lat, lon)
    flight = plan({"lat": lat, "lon": lon, "near": near}, *(wind or (0.0, 0.0)))
    used, ok = flight["relocation"] or flight, checks([flight], wind and wind[0], None)
    lines = []
    if wind is None:
        ok["battery_ok"] = None  # it depends on the wind
        lines.append("The wind could not be read, so wind and battery are not checked.")
    else:
        lines.append(f"Flight check: wind {wind[0]:.1f} m/s (limit {DRONE['max_wind_ms']:.0f} m/s), {used['battery']['remaining_pct']}% battery left after "
                     f"landing, {used['total_time_min']:.0f} minutes in the air.")
    if flight["relocation"]:
        lines.append(f"The ground station is {flight['distance_km']:.0f} km away, too far for the battery: launch from {used['distance_km']:.0f} km away.")
    red = used["airspace"]["zone"] == "red"
    lines.append(f"The nearest airport's edge is about {used['airspace']['distance_km']} km away: "
                 + (f"stay below {used['airspace']['max_agl_m']} m." if ok["airspace_ok"] else
                    "only the Central Government can allow drones there, so no flight is suggested." if red else "air traffic control must allow the flight."))
    if not red:
        lines.append(POLICE)
    lines.append("Visibility is not measured: check it on site before take-off.")
    status = ("no_go" if red or ok["weather_ok"] is False or ok["battery_ok"] is False else "not_checked" if wind is None
              else "permission" if not ok["airspace_ok"] else "check_visibility")
    return {**ok, "status": status, "lines": lines, "plan": flight}
