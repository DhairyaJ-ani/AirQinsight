import asyncio
import logging
import io
from pathlib import Path
import re
from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile
import numpy as np
import pandas as pd
import rasterio

from app.core.config import get_supabase
from app.dependencies import get_current_user, require_operator
from app.models.downscale import DownscaleMapResponse
from app.services import downscale_service, latest_days, upload_data
from ml_engine.plume import STEP_MIN, wind_at

router = APIRouter()
MAX_UPLOAD_BYTES = 32 * 1024 * 1024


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

    dates = upload_data.available_dates(pol_key)
    return {
        "dates": dates,
        "count": len(dates),
        "pollutant": pol_key,
        "source": str(upload_data.data_dir(pol_key)) if dates else "none",
        "default_date": upload_data.default_date(pol_key),
        "preliminary": latest_days.preliminary(pol_key),
    }



@router.get(
    "/hotspots",
    summary="Get top NO2 pollution hotspots across the region",
    tags=["downscale"],
)
async def get_hotspots(
    date: Optional[str] = Query(None, description="Date in YYYY-MM-DD format (default: the latest clear day)"),
    limit: int = 8,
) -> dict:
    """
    Extract highest NO2 concentration coordinates from the uploaded Sentinel-5P GeoTIFFs,
    returning coordinates, NO2 column (µmol/m²), locality name, and severity.
    """
    from app.services.upload_data import read_day, available_dates

    dates = available_dates()
    target_date = date if date and date in dates else (upload_data.default_date() or "")
    try:
        arr, t, used = read_day(target_date)
    except Exception as e:
        logging.getLogger(__name__).exception("Request failed")
        raise HTTPException(status_code=500, detail="Failed to read NO2 data. Please try again later.")

    valid_mask = ~np.isnan(arr)
    valid_indices = np.argwhere(valid_mask)
    sorted_pts = sorted(valid_indices, key=lambda idx: arr[idx[0], idx[1]], reverse=True)

    from ml_engine.report.station_check import nearest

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

        # A cell of ~3.9 km has no single culprit: say only where it is
        station = nearest(lat, lon)
        best_name = f"{station['station']} area" if station["km"] <= 4 else f"{lat:.2f}°N, {lon:.2f}°E"
        best_desc = f"High NO₂ in the whole air column of a ~3.9 km cell, {station['km']} km from CPCB station {station['station']}"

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


@router.get("/layer", summary="One layer of the home map as a GeoTIFF", tags=["downscale"])
def get_layer(
    date: str,
    kind: Literal["raw", "filled", "fine"],
    pollutant: Literal["no2", "pm25", "pm10", "so2", "o3", "co"] = "no2",
    current_user: dict = Depends(get_current_user),
) -> Response:
    """`raw`: as observed, cloudy cells empty; `filled`: clouds estimated; `fine`: NO2 on the ~250 m grid."""
    try:
        return Response(upload_data.as_tif(*upload_data.layer(date, pollutant, kind)), media_type="image/tiff")
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/process", summary="Fill the clouds of an uploaded GeoTIFF and make it finer where the model can", tags=["downscale"])
def process_upload(
    file: UploadFile = File(...),
    output: Literal["json", "tif"] = "json",
    current_user: dict = Depends(require_operator),
):
    """The grids for the upload page, or (`output=tif`) the best result as a GeoTIFF."""
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The file is larger than 32 MB.")
    try:
        r = upload_data.process(content, file.filename or "")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    if output == "tif":
        best, transform = (r["fine"], r["fine_transform"]) if r["fine"] is not None else (r["filled"], r["transform"])
        if best is None:
            raise HTTPException(status_code=422, detail="The whole file is cloud: there is nothing to save.")
        return Response(upload_data.as_tif(best, transform), media_type="image/tiff")

    def grid(arr):
        if arr is None:
            return None
        return {"width": arr.shape[1], "height": arr.shape[0],
                "values": [round(float(v), 2) if np.isfinite(v) else None for v in arr.ravel()]}

    scores = None
    if r["method"] == "model":
        import json

        from ml_engine.service import _files_run_dir, downscale_holdout

        held_out = downscale_holdout(json.loads((_files_run_dir(upload_data.period_dir(r["date"])) / "report.json").read_text()))
        scores = {"downscaler_r2": round(held_out["r2"], 2), "cloud_error": upload_data.CLOUDY_ERROR}
    return {**{k: grid(r[k]) for k in ("raw", "filled", "fine")}, "method": r["method"], "date": r["date"],
            "units": "µmol/m²" if r["is_no2"] else None, "cloud_percent": r["cloud_percent"], "scores": scores}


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
