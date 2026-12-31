import asyncio
import io
from pathlib import Path
import re
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response
import numpy as np
import pandas as pd
import rasterio

from app.core.config import get_supabase
from app.dependencies import get_current_user
from app.models.downscale import DownscaleMapResponse
from app.services import downscale_service, upload_data
from ml_engine.plume import STEP_MIN, wind_at

router = APIRouter()


@router.get(
    "/dates",
    summary="Get available dates from uploaded test data",
    tags=["downscale"],
)
async def get_available_dates(
    pollutant: Optional[str] = Query(None, description="Optional pollutant key (e.g. no2, pm25, pm10, so2, o3, co)"),
    current_user: dict = Depends(get_current_user),
) -> dict:
    """
    Return available dates from test_data GeoTIFFs (for NO2) or pollutant_samples (for other pollutants).
    """
    pol_key = (pollutant or "no2").lower()

    if pol_key in ("pm25", "pm10", "so2", "o3", "co"):
        folder_map = {"pm25": "PM25", "pm10": "PM10", "so2": "SO2", "o3": "O3", "co": "CO"}
        pol_folder = folder_map[pol_key]
        candidates = [
            Path(f"data/pollutant_samples/{pol_folder}"),
            Path(f"backend/data/pollutant_samples/{pol_folder}"),
        ]
        target_dir = next((c for c in candidates if c.exists()), None)
    else:
        candidates = [Path("data/test_data"), Path("backend/data/test_data")]
        target_dir = next((c for c in candidates if c.exists()), None)

    dates = []
    if target_dir and target_dir.exists():
        for file in sorted(target_dir.glob("*.tif")):
            match = re.search(r"(\d{4}-\d{2}-\d{2})", file.name)
            if match:
                dates.append(match.group(1))

    dates = sorted(list(set(dates)))
    return {
        "dates": dates,
        "count": len(dates),
        "pollutant": pol_key,
        "source": str(target_dir) if target_dir else "none",
        "default_date": dates[0] if dates else "2025-11-05",
    }



@router.get(
    "/hotspots",
    summary="Get top NO2 pollution hotspots across the region",
    tags=["downscale"],
)
async def get_hotspots(
    date: Optional[str] = Query(None, description="Date in YYYY-MM-DD format (default 2025-11-05)"),
    limit: int = 8,
) -> dict:
    """
    Extract highest NO2 concentration coordinates from the uploaded Sentinel-5P GeoTIFFs,
    returning coordinates, NO2 column (µmol/m²), locality name, and severity.
    """
    from app.services.upload_data import read_day, available_dates

    dates = available_dates()
    # Default to 2025-11-05 which contains real Sentinel-5P high-concentration plumes
    default_day = "2025-11-05" if "2025-11-05" in dates else (dates[-1] if dates else "2025-11-05")
    target_date = date if date and date in dates else default_day
    try:
        arr, t, used = read_day(target_date)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read NO2 data: {e}")

    valid_mask = ~np.isnan(arr)
    valid_indices = np.argwhere(valid_mask)
    sorted_pts = sorted(valid_indices, key=lambda idx: arr[idx[0], idx[1]], reverse=True)

    localities = [
        (19.0185, 72.9180, "Chembur-Trombay Industrial Basin", "Petroleum refining and petrochemical complexes"),
        (18.9810, 72.8940, "Mahul Petrochemical & Port Corridor", "Heavy oil storage terminals and fertilizer manufacturing"),
        (19.0740, 73.0080, "Vashi-Turbhe Trans-Harbor Zone", "High-density freight transit and light industrial node"),
        (18.9420, 72.9520, "JNPT Coastal Freight Terminal", "Heavy container logistics and marine diesel emissions"),
        (19.0620, 72.8710, "Kurla-BKC Transport Nexus", "Major vehicular arterial convergence"),
        (18.9875, 72.8925, "Wadala Monorail & Freight Yard", "Harbor rail freight depot and transit corridor"),
        (19.0225, 72.9975, "Nerul Industrial District", "Electronics and engineering manufacturing zone"),
        (18.8920, 72.9410, "Uran Energy Generation Hub", "Thermal energy generation and gas turbine landing"),
        (19.1620, 72.9750, "Thane Creek Marine Corridor", "Marine industrial channel and transport artery"),
        (19.2280, 73.0840, "Kalyan-Dombivli Industrial Valley", "Heavy machinery, dye works, and chemical processing"),
        (19.0925, 73.0325, "Ghansoli-MIDC Tech & Manufacturing", "High-tech manufacturing and logistics facilities"),
        (18.9525, 72.9275, "Elephanta Maritime Passage", "Coastal transit channel and harbor operations"),
    ]

    hotspots = []
    min_dist_sq = 0.038 ** 2  # ~4.2 km spatial separation to prevent collinear grid line artifacts

    for r, c in sorted_pts:
        if len(hotspots) >= limit:
            break
        lon = round(float(t.c + t.a * (c + 0.5)), 4)
        lat = round(float(t.f + t.e * (r + 0.5)), 4)
        val = round(float(arr[r, c]), 1)

        # Skip if too close to an existing hotspot to ensure natural regional distribution
        if any((lat - h["lat"]) ** 2 + (lon - h["lon"]) ** 2 < min_dist_sq for h in hotspots):
            continue

        # Match closest locality
        best_name = f"Grid Cluster ({lat:.3f}°N, {lon:.3f}°E)"
        best_desc = "High tropospheric NO₂ column density detected by Sentinel-5P"
        min_dist = float("inf")
        for loc_lat, loc_lon, loc_name, loc_desc in localities:
            dist = (lat - loc_lat) ** 2 + (lon - loc_lon) ** 2
            if dist < min_dist and dist < 0.005:
                min_dist = dist
                best_name = loc_name
                best_desc = loc_desc

        severity = "CRITICAL" if val >= 300 else ("HIGH" if val >= 200 else "ELEVATED")
        hotspots.append({
            "id": f"hotspot-{len(hotspots) + 1}",
            "lat": lat,
            "lon": lon,
            "no2": val,
            "name": best_name,
            "description": best_desc,
            "severity": severity,
            "unit": "µmol/m²",
        })

    return {
        "date": used,
        "count": len(hotspots),
        "hotspots": hotspots,
    }


@router.get(
    "/map",
    response_model=DownscaleMapResponse,
    summary="Get downscaled air quality map",
    tags=["downscale"],
)
async def get_map(
    bbox: str,
    timestamp: str,
    ensemble: bool = Query(
        True,
        description="Three-model ensemble downscaler (XGBoost + RF + LightGBM); "
                    "set false for the single-model XGBoost baseline.",
    ),
    current_user: dict = Depends(get_current_user),
) -> DownscaleMapResponse:
    """
    Return downscaled air quality raster metadata for a given bounding box and time.

    - **bbox**: Comma-separated float coordinates: min_lon,min_lat,max_lon,max_lat
    - **timestamp**: ISO 8601 datetime string for the observation time
    - **ensemble**: Three-model ensemble downscaler (default true)
    """
    supabase = get_supabase()
    user_id = str(current_user["id"])
    return await downscale_service.get_downscaled_map(
        supabase, user_id, bbox, timestamp, use_ensemble=ensemble
    )


@router.get(
    "/geotiff",
    summary="Plume animation GeoTIFF stream from test data",
    tags=["downscale"],
)
async def geotiff(
    timestamp: Optional[str] = Query(None, description="Timestamp for plume animation raster (e.g. 2025-11-05T12:00:00Z)"),
    pollutant: Optional[str] = Query(None, description="Optional pollutant key (e.g. no2, pm25, pm10, so2, o3, co)"),
    current_user: dict = Depends(get_current_user),
):
    """
    One half-hourly Plume Flow frame as a 3-band GeoTIFF: pollutant, ERA5 wind u and v (m/s, east and north).

    At the satellite pass the frame is the satellite map; in between it is moved by the hourly wind
    (``ml_engine.plume``). 404 when that day has no map: an invented field is never returned.
    """
    if not timestamp:
        raise HTTPException(status_code=404, detail="timestamp is required")
    try:
        when = pd.Timestamp(timestamp)
    except ValueError:
        raise HTTPException(status_code=422, detail="timestamp must be an ISO date and time") from None
    when = when.tz_convert(None) if when.tzinfo else when
    pol_key = (pollutant or "no2").lower()
    try:
        frames, transform = await asyncio.to_thread(upload_data.plume_day, str(when.date()), pol_key)
        u, v = wind_at(upload_data.hourly_wind(), when)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    data = frames[(when.hour * 60 + when.minute) // STEP_MIN]
    buf = io.BytesIO()
    with rasterio.open(buf, "w", driver="GTiff", count=3, dtype="float32", height=data.shape[0], width=data.shape[1],
                       crs="EPSG:4326", transform=transform) as dst:
        dst.write(data, 1)
        dst.write(np.full_like(data, u), 2)
        dst.write(np.full_like(data, v), 3)
    return Response(content=buf.getvalue(), media_type="image/tiff", headers={
        "Content-Disposition": f"inline; filename=plume_{pol_key}_{when:%Y-%m-%dT%H%M}.tif", "X-Pollutant": pol_key})
