import logging
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from app.core.config import get_supabase
from app.dependencies import get_current_user
from app.models.trends import (
    TrendsResponse,
)
from app.services import trends_service

router = APIRouter()

Pollutant = Literal["no2", "pm25", "pm10", "so2", "o3", "co"]
_ALLOWED_HOURS = {3, 6, 12, 24}
@router.get(
    "/predict",
    response_model=TrendsResponse,
    summary="Get NO2 trend predictions for a location",
    tags=["trends"],
)
async def get_predictions(
    lat: float,
    lon: float,
    hours: int,
    current_user: dict = Depends(get_current_user),
) -> TrendsResponse:

    """
    Return NO₂ concentration predictions for the given coordinates and time horizon.

    - **lat**: Latitude of the target location
    - **lon**: Longitude of the target location
    - **hours**: Forecast horizon in hours — must be one of 3, 6, 12, or 24
    """
    if hours not in _ALLOWED_HOURS:
        raise HTTPException(
            status_code=422,
            detail=f"'hours' must be one of {sorted(_ALLOWED_HOURS)}, got {hours}",
        )
    supabase = get_supabase()
    user_id = str(current_user["id"])
    return await trends_service.get_predictions(supabase, user_id, lat, lon, hours)


@router.get(
    "/point",
    summary="Pollutant value at a point from the uploaded data for a date, with the forecast model's predictions",
    tags=["trends"],
)
async def get_point(
    lat: float,
    lon: float,
    date: str | None = None,
    pollutant: str = "no2",
    current_user: dict = Depends(get_current_user),
) -> dict:
    """
    For the pinpoint intelligence card: the value at the point in that day's uploaded GeoTIFF (the same data
    the map heatmap and Plume Flow show) and the forecasting model's +3/+6/+12/+24 h predictions from it.

    - **date**: YYYY-MM-DD from `GET /downscale/dates` (default: the first uploaded day)
    - **pollutant**: one of no2, pm25, pm10, so2, o3, co (default: no2)
    """
    import asyncio

    from app.services import upload_data

    dates = upload_data.available_dates(pollutant=pollutant)
    if not dates:
        raise HTTPException(status_code=404, detail=f"No uploaded data for {pollutant}")
    try:
        return await asyncio.to_thread(upload_data.point_forecast, lat, lon, date or dates[0], pollutant=pollutant)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


class ExportSite(BaseModel):
    id: str = Field(max_length=200)
    name: str = Field(max_length=300)
    category: str = Field(max_length=50)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


class ExportRequest(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    pollutant: Pollutant = "no2"
    name: str = Field(max_length=300)
    sites: list[ExportSite] = Field(default=[], max_length=50)


@router.post("/export", summary="The pinned point as a formatted Excel file", tags=["trends"])
async def export_point(body: ExportRequest, current_user: dict = Depends(get_current_user)) -> Response:
    """The day's value, the forecast, what adds NO2 and the nearby sites (.xlsx). 404 when the place or day has no data."""
    import asyncio

    from app.services import trend_export

    try:
        data = await asyncio.to_thread(trend_export.workbook, body.lat, body.lon, body.date, body.pollutant, body.name,
                                       [s.model_dump() for s in body.sites])
    except (LookupError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return Response(data, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


@router.get("/wind", summary="ERA5 wind arrows of an uploaded day", tags=["trends"])
async def get_wind(date: str, current_user: dict = Depends(get_current_user)) -> list[dict]:
    """ERA5 10 m wind (`u` east, `v` north, m/s) at the satellite pass; an empty list when it is not stored."""
    import asyncio

    from app.services import upload_data

    try:
        return await asyncio.to_thread(upload_data.wind_arrows, date)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get(
    "/station",
    summary="NO2 or PM2.5 forecast (XGBoost + LightGBM) at the CPCB station nearest to a point",
    tags=["trends"],
)
async def get_station_forecast(
    lat: float,
    lon: float,
    pollutant: Pollutant = "no2",
    current_user: dict = Depends(get_current_user),
) -> dict:
    """
    NO2 or PM2.5 (µg/m³) at the nearest working CPCB station 1 to 24 hours after its latest reading (`valid_at`;
    readings arrive 2 to 10 hours late). Other pollutants: the readings only. `accuracy` holds the errors measured on days the model never saw.
    The value is for the station, not for the exact point: see `distance_km`.
    """
    import asyncio

    from app.services import station_forecast_service

    try:
        return await asyncio.to_thread(station_forecast_service.nearest_station_forecast, lat, lon, pollutant)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:  # CPCB feed outage, timeout
        logging.getLogger(__name__).exception("Request failed")
        raise HTTPException(status_code=503, detail="Station forecast failed. Please try again later.")


@router.get("/live-map", summary="Today's CPCB readings and the NO2 forecast as hourly maps of a city", tags=["trends"])
async def get_live_map(
    city: Literal["mumbai", "delhi"],
    pollutant: Pollutant = "no2",
    current_user: dict = Depends(get_current_user),
) -> dict:
    """Hourly frames (`values`: rows from north to south, `stations`: the readings behind them, same order as the
    `stations` list): the last 24 h as measured and, for NO2 and PM2.5, 24 h of forecast (`forecast: true`)."""
    import asyncio

    from app.services import station_forecast_service

    try:
        return await asyncio.to_thread(station_forecast_service.live_map, city, pollutant)
    except Exception as exc:  # CPCB feed outage, timeout
        logging.getLogger(__name__).exception("Request failed")
        raise HTTPException(status_code=503, detail="Live readings are not available. Please try again later.")
