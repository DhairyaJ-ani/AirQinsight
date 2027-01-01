"""Source assessment endpoint: local pollutant value at a source location + surrounding stats.

Reads from the same bundled GeoTIFF datasets served by ``/downscale/geotiff`` and
``/historical/geotiff``.  Provides the Analysis Agent's evidence-based interpretation
that is displayed in the Home page marker popup.

Scientific safeguards
---------------------
* Returns NaN / null when the source coordinate falls outside the raster extent.
* Cloudy NO2 cells hold the model's estimate, as on the map, and are labelled as estimated.
* Labels satellite column data distinctly from surface concentration.
* Never invents concentration values or attributes a facility as non-compliant from
  a satellite hotspot alone.
* O₃ and NO₂ secondary formation is explicitly noted where relevant.
"""

from __future__ import annotations

import asyncio
import math
from typing import Optional

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query

from app.dependencies import get_current_user
from app.services import latest_days
from app.services import site_evidence, upload_data
from app.services.site_evidence import CLEAR_PERCENT, HELD
from app.services.station_forecast_service import covered_city
from ml_engine.report.station_check import nearest, stored_day_mean

router = APIRouter()

ELEVATED_PERCENT = CLEAR_PERCENT


# ── Raster helpers ─────────────────────────────────────────────────────────────

def _pixel_at(arr: np.ndarray, transform, lat: float, lon: float):
    """Return (row, col) for a geographic coordinate, or None if out of bounds."""
    from rasterio.transform import rowcol
    try:
        row, col = rowcol(transform, lon, lat)
        if 0 <= row < arr.shape[0] and 0 <= col < arr.shape[1]:
            return int(row), int(col)
    except Exception:
        pass
    return None


def _surrounding_stats(
    arr: np.ndarray,
    transform,
    lat: float,
    lon: float,
    radius_deg: float,
) -> dict:
    """
    Compute mean / median / max / valid_fraction across pixels within a geographic radius.
    Returns dict with all fields or empty-dict if no valid pixels.
    """
    height, width = arr.shape
    # Estimate pixel size from transform
    px_lat = abs(transform.e)  # degrees per row
    px_lon = abs(transform.a)  # degrees per col

    row_radius = max(1, int(math.ceil(radius_deg / px_lat)))
    col_radius = max(1, int(math.ceil(radius_deg / px_lon)))

    # Row / col of center
    from rasterio.transform import rowcol
    try:
        center_row, center_col = rowcol(transform, lon, lat)
    except Exception:
        return {}

    r0 = max(0, center_row - row_radius)
    r1 = min(height, center_row + row_radius + 1)
    c0 = max(0, center_col - col_radius)
    c1 = min(width, center_col + col_radius + 1)

    patch = arr[r0:r1, c0:c1]
    valid = patch[np.isfinite(patch)]

    total_pixels = patch.size
    if total_pixels == 0:
        return {}
    valid_fraction = round(float(len(valid)) / total_pixels, 3)
    if len(valid) == 0:
        return {
            "valid_pixel_fraction": 0.0,
            "note": "All pixels in neighbourhood are NoData (cloud-masked or missing).",
        }

    return {
        "mean": round(float(np.mean(valid)), 2),
        "median": round(float(np.median(valid)), 2),
        "max": round(float(np.max(valid)), 2),
        "min": round(float(np.min(valid)), 2),
        "std": round(float(np.std(valid)), 2),
        "valid_pixel_count": int(len(valid)),
        "total_pixel_count": int(total_pixels),
        "valid_pixel_fraction": valid_fraction,
        "radius_deg": radius_deg,
        "analysis_method": "mean/median/max over valid (non-NaN) pixels in rectangular neighbourhood",
    }


# ── Pollutant metadata lookup ──────────────────────────────────────────────────

_POLLUTANT_META = {
    "no2": {
        "display": "NO₂",
        "units": "µmol/m²",
        "measurement_type": "satellite_column",
        "source": "Sentinel-5P TROPOMI OFFL L3",
        "naaqs_note": "Column density cannot be directly compared to CPCB 24-h surface NAAQS (80 µg/m³).",
        "formation_note": "NO₂ is primarily emitted from combustion (traffic, industry). Elevated satellite columns near a facility are consistent with emission but do not constitute a violation finding.",
    },
    "pm25": {
        "display": "PM₂.₅",
        "units": "µg/m³",
        "measurement_type": "surface_concentration",
        "source": "CAMS global analysis (~40 km, resampled to the map grid)",
        "naaqs_note": "CPCB 24-h NAAQS for PM₂.₅: 60 µg/m³. WHO 24-h guideline: 15 µg/m³.",
        "formation_note": "PM₂.₅ has both primary emission (combustion, dust) and secondary formation (photochemical) sources. Attribution to a specific facility requires receptor modelling and ground measurements.",
    },
    "pm10": {
        "display": "PM₁₀",
        "units": "µg/m³",
        "measurement_type": "surface_concentration",
        "source": "CAMS global analysis (~40 km, resampled to the map grid)",
        "naaqs_note": "CPCB 24-h NAAQS for PM₁₀: 100 µg/m³. WHO 24-h guideline: 45 µg/m³.",
        "formation_note": "PM₁₀ includes mineral dust, construction dust, and coarse combustion particles. Source attribution requires wind direction and dispersion modelling.",
    },
    "so2": {
        "display": "SO₂",
        "units": "µg/m³",
        "measurement_type": "surface_concentration",
        "source": "CAMS global analysis (~40 km, resampled to the map grid)",
        "naaqs_note": "CPCB 24-h NAAQS for SO₂: 80 µg/m³. WHO 24-h guideline: 40 µg/m³.",
        "formation_note": "SO₂ is a primary indicator of high-sulphur fuel combustion (power plants, refineries, shipping). A nearby peak is a stronger indicator of industrial origin than for secondary species.",
    },
    "o3": {
        "display": "O₃",
        "units": "µg/m³",
        "measurement_type": "surface_concentration",
        "source": "CAMS global analysis (~40 km, resampled to the map grid)",
        "naaqs_note": "CPCB 8-h NAAQS for O₃: 100 µg/m³. WHO 8-h guideline: 100 µg/m³.",
        "formation_note": "O₃ is a secondary pollutant formed from NOₓ and VOCs under sunlight. It is often LOWER near industrial sources (due to NO titration) and HIGHER in downwind suburban areas. Attributing O₃ elevation to a nearby facility without photochemical modelling is not scientifically valid.",
    },
    "co": {
        "display": "CO",
        "units": "µg/m³",
        "measurement_type": "surface_concentration",
        "source": "CAMS global analysis (~40 km, resampled to the map grid)",
        "naaqs_note": "CPCB 8-h NAAQS for CO: 2 mg/m³ (2000 µg/m³).",
        "formation_note": "CO is a primary combustion product. Elevated levels near industrial or traffic sources are physically plausible but confirmation requires in-situ measurements.",
    },
}


# ── Analysis Agent interpretation ─────────────────────────────────────────────

def _build_agent_interpretation(
    pollutant: str,
    source_name: str,
    local_value: float | None,
    surrounding: dict,
    evidence: dict | None = None,
    estimated: bool = False,
    station: dict | None = None,
    fine: dict | None = None,
) -> dict:
    """The Analysis Agent's answer: what was measured, the conclusion, each check behind it, and how sure it is."""
    meta = _POLLUTANT_META.get(pollutant, _POLLUTANT_META["no2"])
    pol_disp, units = meta["display"], meta["units"]
    satellite = pollutant == "no2"
    cell_km = 3.9 if satellite else 40
    if satellite:
        measures = ("NO₂ in the whole air column above a ~3.9 km map cell, seen by Sentinel-5P at about 13:30. "
                    "It is not this site's own emission, and not the level at breathing height.")
        if fine:
            measures = ("The 250 m figure is our downscaled estimate of NO₂ at ground level in this site's cell. The checks below use two years "
                        "of Sentinel-5P satellite images, which show NO₂ in the whole air column over ~3.9 km cells at about 13:30.")
    else:
        measures = (f"{pol_disp} at ground level from the CAMS global model, whose cells are ~40 km wide. "
                    "It describes the city, not one site.")

    checks = list((evidence or {}).get("checks", []))
    alternatives: list[str] = []
    if local_value is None:
        statement = f"No {pol_disp} data here: the place is outside the map, or the whole day was cloudy."
        level, reason = "insufficient", "There is no value to judge."
    elif not satellite:
        statement = (f"{pol_disp} around here was {local_value:.0f} {units} that day. This map is too coarse to say anything "
                     f"about {source_name} itself.")
        level, reason = "city-level", "The ~40 km model shows how the city's air changes from day to day, not single sites."
        if pollutant == "o3":
            alternatives.append("O₃ forms in sunlight downwind of the city, and fresh exhaust can even lower it nearby.")
        elif pollutant in ("pm25", "pm10"):
            alternatives.append("Dust and smoke travel far, so much of it can come from outside the city.")
    else:
        mean = surrounding["mean"]
        difference = round((local_value / mean - 1) * 100) if mean else 0
        checks.insert(0, {
            "name": "That day against its surroundings",
            "result": "supports" if difference >= ELEVATED_PERCENT else "against" if difference < 0 else "unclear",
            "text": f"{local_value:.0f} {units}{' (estimated, cloudy that day)' if estimated else ''} here, {mean:.0f} on average "
                    f"around it: {abs(difference)}% {'above' if difference >= 0 else 'below'}."})
        kind, others = (evidence or {}).get("kind"), (evidence or {}).get("others")
        wind = next((c["result"] for c in checks if c["name"] == "Wind"), None)
        whose = f"{source_name} or one of the {len(others)} other sites here" if others else f"{source_name}, or traffic and sites not on the map"
        if kind == "above":
            statement = ("This place is usually dirtier than its surroundings, so a lasting source is likely in this map cell"
                         + (", and the wind check agrees" if wind == "supports" else "") + f". It could be {whose}.")
        elif kind == "below":
            statement = (f"This place is usually cleaner than its surroundings. If {source_name} emits NO₂, it is too little "
                         "to stand out from space.")
        elif kind == "mixed" and not evidence["clear"]:
            statement = (f"This place is somewhat more often {evidence['lean']} its surroundings, but not often enough to call it a "
                         f"lasting pattern. The maps neither point to {source_name} nor rule it out.")
        elif kind == "mixed":
            statement = ("This place is sometimes above and sometimes below its surroundings. There is no lasting sign of "
                         f"{source_name}; weather and city traffic explain the changes better.")
        else:
            statement = "Too few clear days here to see a pattern."
        clear = bool((evidence or {}).get("clear"))
        level = "low" if not kind else "high" if clear else "moderate"
        reason = (f"The answer rests on two years of clear days. In our test, {HELD[clear]}% of places with "
                  f"{'a pattern as clear as this' if clear else 'such a borderline pattern'} in the first year kept it in the second. "
                  "This is about the place, not proof against one site." if kind else "It needs at least 20 clear days.")
        alternatives.append("Road traffic, ships and homes also emit NO₂ and are in the same cell.")
        if station and station["reading"] is not None:
            checks.append({"name": "CPCB station that day", "result": "unclear",
                           "text": f"{station['station']} station, {station['km']} km away, measured {station['reading']:.0f} µg/m³ "
                                   "at ground level (daily average). It shows the air people breathe there, not this site's share."})

    return {
        "measures": measures,
        "attribution_statement": statement,
        "confidence_level": level,
        "confidence_reason": reason,
        "checks": checks,
        "alternative_explanations": alternatives,
        "limitations": [
            *(["The 250 m figure is an estimate from the satellite, roads, buildings and weather, not a measurement at this site. "
               "At CPCB stations it is typically off by about 20 µg/m³."] if fine else []),
            f"One {'satellite' if satellite else 'map'} cell is ~{cell_km} km wide, so it holds the sum of everything inside it.",
            *(["On a cloudy day the value is a model estimate. Tested on hidden cloud shapes, it is typically off by "
               f"{upload_data.CLOUDY_ERROR} µmol/m²."] if estimated else []),
            meta["naaqs_note"],
            meta["formation_note"],
        ],
        "measurement_metadata": {
            "measurement_type": meta["measurement_type"],
            "units": units,
            "source_dataset": meta["source"] + (" (cloudy cell: filled by the model)" if estimated else ""),
            "spatial_resolution_km": cell_km,
            "coarse_cell_note": (f"Downscaled from ~{cell_km} km satellite cells to 250 m: an estimate, not a point measurement." if fine
                                 else f"Value represents a ~{cell_km} km grid cell mean, not a point measurement."),
        },
    }


# ── Main endpoint ──────────────────────────────────────────────────────────────

@router.get(
    "/source-assessment",
    summary="Local pollutant value + Analysis Agent interpretation at a source location",
    tags=["analyze"],
)
async def source_assessment(
    lat: float = Query(..., description="Source latitude"),
    lon: float = Query(..., description="Source longitude"),
    pollutant: str = Query("no2", description="Pollutant key (no2, pm25, pm10, so2, o3, co)"),
    date: str = Query(..., description="Observation date YYYY-MM-DD"),
    source_name: str = Query("Unknown source", description="Human-readable source name"),
    source_category: str = Query("UNKNOWN", description="Source category (FACTORY, POWER_PLANT, TRAFFIC_CORRIDOR, etc.)"),
    source_id: Optional[str] = Query(None, description="Source identifier"),
    radius_km: float = Query(5.0, description="Neighbourhood analysis radius in km", ge=0.5, le=50.0),
    identification_status: str = Query(
        "candidate_source",
        description="Identification status: known_source, candidate_source, candidate_location, insufficient_evidence",
    ),
    current_user: dict = Depends(get_current_user),
) -> dict:
    """
    Return local pollutant value at a source coordinate and surrounding statistics.
    The Analysis Agent evidence chain is included without fabricating attribution.
    """
    pol_key = pollutant.lower()
    if pol_key not in _POLLUTANT_META:
        raise HTTPException(status_code=422, detail=f"Unsupported pollutant '{pollutant}'. Use: no2, pm25, pm10, so2, o3, co")

    meta = _POLLUTANT_META[pol_key]

    if date not in upload_data.available_dates(pol_key):
        raise HTTPException(status_code=404, detail=f"No {pol_key} map for {date}")
    arr, transform, _ = upload_data.read_day(date, pol_key)  # the map the page shows, cloudy cells filled
    pixel = _pixel_at(arr, transform, lat, lon)
    value = float(arr[pixel]) if pixel else math.nan
    local_value = round(value, 3) if math.isfinite(value) else None
    estimated = local_value is not None and upload_data.cloudy(pol_key, date)[pixel]
    surrounding = _surrounding_stats(arr, transform, lat, lon, radius_km * 0.009) if local_value is not None else {}

    station = None
    if pol_key == "no2" and covered_city(lat, lon):
        station = nearest(lat, lon, date)
        station["reading"] = stored_day_mean(station["sensor_id"], date)
    evidence = site_evidence.assess(*pixel, date, value, pol_key, source_name) if local_value is not None else None
    fine = await asyncio.to_thread(site_evidence.cell_drivers, lat, lon, date) if pol_key == "no2" and local_value is not None else None
    interpretation = _build_agent_interpretation(
        pol_key, source_name, local_value, surrounding, evidence, bool(estimated), station, fine)

    return {
        "source_id": source_id,
        "source_name": source_name,
        "source_category": source_category,
        "identification_status": identification_status,
        "selected_pollutant": pol_key,
        "pollutant_display": meta["display"],
        "dataset_id": upload_data.dataset_id(pol_key, date),
        "observation_date": date,
        "source_location": {"lat": lat, "lon": lon},
        "source_provenance": meta["source"] if date not in latest_days.preliminary(pol_key)
        else f"{meta['source'].replace('OFFL', 'near real time')}, preliminary",
        "cell": fine,  # the downscaled 250 m cell; None on days without a stored fine map
        "local_value": local_value,
        "local_units": meta["units"],
        "typical_error": upload_data.CLOUDY_ERROR if estimated else None,
        "measurement_type": meta["measurement_type"],
        "in_raster_extent": pixel is not None,
        "ground_station": station,
        "surrounding_statistics": surrounding,
        "analysis_radius_km": radius_km,
        "agent_interpretation": interpretation,
        "data_availability": ("out_of_extent" if pixel is None else "nodata" if local_value is None
                              else "estimated" if estimated else "available"),
    }
