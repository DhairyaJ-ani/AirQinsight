import logging
import io
from pathlib import Path
import re
from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile
import numpy as np
import rasterio

from app.core.config import get_supabase
from app.dependencies import get_current_user, require_operator
from app.models.downscale import DownscaleMapResponse
from app.services import downscale_service, upload_data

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
    Serves a multi-band GeoTIFF with pollutant concentration/column, wind U, and wind V interpolated
    across the diurnal cycle for the Plume Flow visualization (requires ``timestamp``).
    """
    # Plume Flow animation mode
    if timestamp:
        date_match = re.search(r"(\d{4}-\d{2}-\d{2})", timestamp)
        target_date = date_match.group(1) if date_match else "2025-11-05"
        pol_key = (pollutant or "no2").lower()

        def _read_date_raster(date_str: str) -> tuple[np.ndarray, dict]:
            fpath = upload_data.day_file(date_str, pol_key)
            if fpath is None:
                raise HTTPException(status_code=404, detail=f"No {pol_key} map for {date_str}")

            with rasterio.open(fpath) as src:
                arr = src.read(1).astype(np.float32)
                prof = src.profile.copy()
                return upload_data.fill_clouds(arr, src.transform, date_str, pol_key), prof

        data_day1, profile = _read_date_raster(target_date)

        # Diurnal progress
        hours = 0.0
        try:
            if "T" in timestamp:
                time_part = timestamp.split("T")[1].replace("Z", "")
                h_m = time_part.split(":")
                hours = float(h_m[0]) + float(h_m[1]) / 60.0
        except Exception:
            hours = 0.0

        try:
            from datetime import datetime, timedelta
            curr_dt = datetime.strptime(target_date, "%Y-%m-%d")
            next_dt = curr_dt + timedelta(days=1)
            next_date_str = next_dt.strftime("%Y-%m-%d")
            data_day2, _ = _read_date_raster(next_date_str)
        except Exception:
            data_day2 = data_day1

        # Smooth cubic transition between day 1 and day 2 conditions
        alpha = float(np.clip(hours / 24.0, 0.0, 1.0))
        smooth_alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        data = (1.0 - smooth_alpha) * data_day1 + smooth_alpha * data_day2

        profile.update(count=3, dtype="float32", driver="GTiff")

        y, x = upload_data.cell_centres(profile["transform"], data.shape)
        u_wind, v_wind = upload_data.day_wind(target_date, y, x)

        buf = io.BytesIO()
        with rasterio.open(buf, "w", **profile) as dst:
            dst.write(data, 1)
            dst.write(u_wind, 2)
            dst.write(v_wind, 3)

        buf.seek(0)
        out_filename = upload_data.day_file(target_date, pol_key).name
        return Response(
            content=buf.getvalue(),
            media_type="image/tiff",
            headers={
                "Content-Disposition": f"inline; filename={out_filename}",
                "X-Pollutant": pol_key,
            },
        )

    raise HTTPException(status_code=404, detail="timestamp is required")
