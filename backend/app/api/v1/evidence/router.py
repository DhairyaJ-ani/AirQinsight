"""Everything needed to check the NO2 map from outside: scores, station pairs, and a map file with its error."""

import datetime as dt
import io
import re
from typing import Annotated, Literal

import numpy as np
import rasterio
import xarray as xr
from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile
from pydantic import AfterValidator

from app.dependencies import require_operator
from app.services import drive_sections, map_picture, research_service, street_readings, upload_data
from ml_engine.report import accuracy, station_hours
from ml_engine.service import _files_run_dir

router = APIRouter()
DriveDate = Annotated[str, Query(pattern="^[0-9]{4}-[0-9]{2}-[0-9]{2}$"), AfterValidator(lambda d: dt.date.fromisoformat(d).isoformat())]
CITE = ("AirQ Insight ground-level NO2 map for Mumbai. Contains modified Copernicus Sentinel data (Sentinel-5P) and "
        "ERA5-Land; calibrated with CPCB readings through OpenAQ. See DATASET_CARD.md.")


@router.get("/accuracy", summary="How the map compares with the CPCB stations", tags=["evidence"])
def get_accuracy() -> dict:
    return {"scores": accuracy.scores(), "often_above_limit": accuracy.priorities(), "limit_ugm3": accuracy.LIMIT, "cite": CITE}


@router.get("/stations", summary="Days above the CPCB limit measured by each station, per period", tags=["evidence"])
def get_stations() -> list[dict]:
    return accuracy.record().to_dict("records")


@router.get("/readings", summary="What every Mumbai station measured on one day (24-hour average, ug/m3), and the uploaded street readings of it", tags=["evidence"])
def get_readings(date: str, pollutant: Literal["no2", "pm25"] = "no2") -> list[dict]:
    return station_hours.readings_of(date, pollutant) + (street_readings.readings_of(date) if pollutant == "no2" and date in upload_data.available_dates() else [])


@router.post("/street", summary="Upload street NO2 readings of a day we have a map of (CSV: time, lat, lon, no2, name)", tags=["evidence"])
def add_street(file: UploadFile = File(...), current_user: dict = Depends(require_operator)) -> dict:
    content = file.file.read(street_readings.MAX_BYTES + 1)
    if len(content) > street_readings.MAX_BYTES:
        raise HTTPException(status_code=413, detail="The file is larger than 5 MB.")
    try:
        return street_readings.save(content)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/street", summary="Remove the uploaded street readings of one day", tags=["evidence"])
def remove_street(date: DriveDate, current_user: dict = Depends(require_operator)) -> dict:
    return {"removed": street_readings.remove(date)}


@router.get("/drive", summary="Road sections of our mobile unit's drive on one day, uncalibrated unless marked otherwise", tags=["evidence"])
def get_drive(date: DriveDate) -> list[dict]:
    return drive_sections.sections_of(date)


@router.get("/drive/check", summary="A drive of our mobile unit against our map of that day", tags=["evidence"])
def get_drive_check(date: DriveDate) -> dict:
    return drive_sections.cross_check(date)


@router.get("/drive/days", summary="The days on which our mobile unit drove", tags=["evidence"])
def get_drive_days() -> list[str]:
    return drive_sections.days()


@router.get("/csv", summary="Every station day: CPCB value, map value, error, sources and model run", tags=["evidence"])
def get_csv() -> Response:
    return Response(accuracy.PAIRS_CSV.read_bytes(), media_type="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={accuracy.PAIRS_CSV.name}"})


@router.get("/research", summary="Hourly readings, daily wind and nearby sites of one Mumbai neighbourhood's station (ZIP of CSV files)", tags=["evidence"])
def get_research(place: str, date: str) -> Response:
    try:
        content, station = research_service.data_file(place, date)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="No station data for this place and day") from exc
    name = re.sub(r"[^A-Za-z0-9]+", "_", f"airq_{station}_{date}")
    return Response(content, media_type="application/zip", headers={"Content-Disposition": f"attachment; filename={name}.zip"})


@router.get("/map", summary="Picture of a stored day's ground-level NO2 with the CPCB readings on top", tags=["evidence"])
def get_map(date: str, lat: float | None = None, lon: float | None = None) -> Response:
    png = map_picture.map_png(date, lat, lon)
    if png is None:
        raise HTTPException(status_code=404, detail=f"No NO2 map is stored for {date}")
    return Response(png, media_type="image/png")


@router.get("/geotiff", summary="Ground-level NO2 of a day (band 1) and the map's typical error (band 2), ug/m3", tags=["evidence"])
def get_geotiff(date: str) -> Response:
    if date not in upload_data.available_dates():
        raise HTTPException(status_code=404, detail=f"No NO2 map for {date}")
    path = _files_run_dir(upload_data.period_dir(date)) / "no2_surface_fine.nc"
    if not path.exists():
        raise HTTPException(status_code=503, detail="The model run of this period is not on this computer")
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        day = ds[next(iter(ds.data_vars))].sel(time=date).squeeze()
        values, x, y = day.values.astype(np.float32), day.x.values, day.y.values
    if y[0] < y[-1]:
        values, y = values[::-1], y[::-1]
    dx, dy = float(x[1] - x[0]), float(y[0] - y[1])
    error = accuracy.score_of(date)["rmse"]
    buffer = io.BytesIO()
    with rasterio.open(buffer, "w", driver="GTiff", dtype="float32", count=2, height=values.shape[0], width=values.shape[1],
                       crs="EPSG:4326", nodata=np.nan, compress="deflate",
                       transform=rasterio.Affine(dx, 0, float(x[0]) - dx / 2, 0, -dy, float(y[0]) + dy / 2)) as dst:
        dst.write(values, 1)
        dst.write(np.where(np.isnan(values), np.nan, error).astype(np.float32), 2)
        dst.set_band_description(1, "ground-level NO2, daily mean")
        dst.set_band_description(2, "typical error (RMSE against CPCB stations, same for every cell)")
        dst.update_tags(units="ug m-3", date=date, citation=CITE, model_run=path.parent.name)
    return Response(buffer.getvalue(), media_type="image/tiff",
                    headers={"Content-Disposition": f"attachment; filename=airq_no2_ground_{date}.tif"})
