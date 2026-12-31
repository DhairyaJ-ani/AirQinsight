"""Flight checks for the Drone Mission Agent: where a flight adds something, and wind, battery and airspace there."""

from __future__ import annotations

import functools
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from app.services import site_evidence, upload_data
from ml_engine.report.flightplan import DRONE, plan
from ml_engine.report.station_check import VERIFY_KM, nearest

log = logging.getLogger(__name__)

WIND_TIMEOUT_S = 12
_POOL = ThreadPoolExecutor(1)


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
    hour = datetime.now(UTC).replace(minute=0, second=0, microsecond=0).isoformat()
    try:
        return _POOL.submit(_wind, round(lat, 1), round(lon, 1), hour).result(WIND_TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001 - a flight check without wind says so
        log.warning("No wind forecast for the flight check: %r", exc)
        return None


@functools.lru_cache(maxsize=1)
def best_target() -> dict | None:
    """The mapped Mumbai cell most in need of a flight: usually above its surroundings, no CPCB station within
    ``VERIFY_KM``, highest usual NO2."""
    stack, transform = site_evidence._history()[1], site_evidence._days("no2")[2]
    y, x = upload_data.cell_centres(transform, stack.shape[1:])
    found = []
    for row in range(stack.shape[1]):
        for col in range(stack.shape[2]):
            kind, above, days = site_evidence.pattern(row, col)
            station = nearest(float(y[row]), float(x[col]))
            if kind == "above" and station["km"] > VERIFY_KM:
                found.append((site_evidence._median(stack[:, row, col]), row, col, above, days, station))
    if not found:
        return None
    _, row, col, above, days, station = max(found, key=lambda f: f[0])
    lat, lon = float(y[row]), float(x[col])
    sites = [s for s in site_evidence.neighbours(row, col, "") or [] if s not in ("Industrial site", "Power plant")]  # unnamed on the map
    return {"lat": lat, "lon": lon, "near": sites[0] if sites else f"{lat:.2f}°N {lon:.2f}°E", "above": above, "days": days,
            "station": station["station"], "km": station["km"]}


def checks(plans: list[dict], wind_ms: float | None, haze: dict | None) -> dict:
    """{vlos_ok, airspace_ok, battery_ok, weather_ok}; None where there was nothing to check."""
    plans = [p.get("relocation") or p for p in plans]  # out of battery range: the plan from the forward launch point
    visibility = ((haze or {}).get("latest") or {}).get("class")
    return {
        "vlos_ok": visibility in ("clear", "light") if visibility else None,
        # "yellow": within 8 km of an airport, air traffic control must agree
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
    lines.append(f"The nearest airport is {used['airspace']['distance_km']} km away: "
                 + (f"no special permission needed up to {used['airspace']['max_agl_m']} m high." if ok["airspace_ok"] else "air traffic control must allow the flight."))
    lines.append("Visibility is not measured: check it on site before take-off.")
    status = ("no_go" if ok["weather_ok"] is False or ok["battery_ok"] is False else "not_checked" if wind is None
              else "permission" if not ok["airspace_ok"] else "check_visibility")
    return {**ok, "status": status, "lines": lines, "plan": flight}
