import io
from pathlib import Path
import re
from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile
import numpy as np
import rasterio

from app.core.config import get_supabase
from app.dependencies import get_current_user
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
        "default_date": next((d for d in reversed(dates) if not upload_data.cloudy(pol_key, d).any()), dates[0]) if dates else None,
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
    current_user: dict = Depends(get_current_user),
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

        held_out = downscale_holdout(json.loads((_files_run_dir(upload_data.data_dir()) / "report.json").read_text()))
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

        folder_map = {"pm25": "PM25", "pm10": "PM10", "so2": "SO2", "o3": "O3", "co": "CO"}
        if pol_key in folder_map:
            pol_folder = folder_map[pol_key]
            candidates = [
                Path(f"data/pollutant_samples/{pol_folder}"),
                Path(f"backend/data/pollutant_samples/{pol_folder}"),
            ]
            test_data_dir = next((c for c in candidates if c.exists()), Path(f"data/pollutant_samples/{pol_folder}"))
            file_prefix = f"{pol_folder}_"
        else:
            candidates = [Path("data/test_data"), Path("backend/data/test_data")]
            test_data_dir = next((c for c in candidates if c.exists()), Path("data/test_data"))
            file_prefix = "no2_raw_coarse_"

        def _read_date_raster(date_str: str) -> tuple[np.ndarray, dict]:
            fpath = test_data_dir / f"{file_prefix}{date_str}.tif"
            if not fpath.exists():
                all_tifs = sorted(test_data_dir.glob("*.tif"))
                if all_tifs:
                    fpath = all_tifs[0]
                else:
                    raise HTTPException(status_code=404, detail="No GeoTIFF test data found")

            with rasterio.open(fpath) as src:
                arr = src.read(1).astype(np.float32)
                prof = src.profile.copy()
                used = re.search(r"(\d{4}-\d{2}-\d{2})", fpath.name)
                return upload_data.fill_clouds(arr, src.transform, used.group(1) if used else date_str, pol_key), prof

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

        rad = (hours / 24.0) * 2.0 * np.pi
        u_wind = np.full_like(data, 4.5 + 2.5 * np.cos(rad))
        v_wind = np.full_like(data, 3.0 + 1.8 * np.sin(rad))

        buf = io.BytesIO()
        with rasterio.open(buf, "w", **profile) as dst:
            dst.write(data, 1)
            dst.write(u_wind, 2)
            dst.write(v_wind, 3)

        buf.seek(0)
        out_filename = f"{file_prefix}{target_date}.tif"
        return Response(
            content=buf.getvalue(),
            media_type="image/tiff",
            headers={
                "Content-Disposition": f"inline; filename={out_filename}",
                "X-Pollutant": pol_key,
            },
        )

    raise HTTPException(status_code=404, detail="timestamp is required")
