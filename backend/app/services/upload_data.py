"""The uploaded daily NO2 GeoTIFFs (backend/data/test_data), read the same way the Plume Flow endpoints read
them (``GET /downscale/dates``, ``GET /downscale/geotiff?timestamp=``), for the home page's pinpoint card and
the area reports."""

from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio


def data_dir(pollutant: str = "no2") -> Path:
    pol_key = (pollutant or "no2").lower()
    folder_map = {"pm25": "PM25", "pm10": "PM10", "so2": "SO2", "o3": "O3", "co": "CO"}
    if pol_key in folder_map:
        folder = folder_map[pol_key]
        candidates = (Path(f"data/pollutant_samples/{folder}"), Path(f"backend/data/pollutant_samples/{folder}"))
    else:
        candidates = (Path("data/test_data"), Path("backend/data/test_data"))

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def available_dates(pollutant: str = "no2") -> list[str]:
    dates = set()
    d = data_dir(pollutant)
    if d.exists():
        for file in d.glob("*.tif"):
            match = re.search(r"(\d{4}-\d{2}-\d{2})", file.name)
            if match:
                dates.add(match.group(1))
    return sorted(dates)


def covers(bbox: tuple[float, float, float, float]) -> bool:
    """Whether the centre of (west, south, east, north) lies in the uploaded NO2 area."""
    files = sorted(data_dir().glob("*.tif"))
    if not files:
        return False
    with rasterio.open(files[0]) as src:
        b = src.bounds
    return b.left <= (bbox[0] + bbox[2]) / 2 <= b.right and b.bottom <= (bbox[1] + bbox[3]) / 2 <= b.top


def _run_day(name: str, date: str, y: np.ndarray, x: np.ndarray):
    """The day of ``name`` (a file of the model run on the uploaded NO2 days) at the cell centres ``y``/``x``; None
    without that run or day."""
    import xarray as xr

    from ml_engine.service import _files_run_dir

    path = _files_run_dir(data_dir()) / name
    if not path.exists():
        return None
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        if date not in ds.time.dt.strftime("%Y-%m-%d").values:
            return None
        return ds.sel(time=date).squeeze().sel(y=y, x=x, method="nearest").load()


def cell_centres(t: rasterio.Affine, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    return t.f + t.e * (np.arange(shape[0]) + 0.5), t.c + t.a * (np.arange(shape[1]) + 0.5)


def fill_clouds(arr: np.ndarray, t: rasterio.Affine, date: str, pollutant: str = "no2") -> np.ndarray:
    """Cloudy (NaN) NO2 cells from the model's gap-filled map; without one, the day's mean. A fully cloudy day
    without a model map stays NaN: there is nothing to show."""
    if not np.isnan(arr).any():
        return arr
    if pollutant == "no2":
        day = _run_day("coarse_gapfilled.nc", date, *cell_centres(t, arr.shape))
        if day is not None:
            arr = np.where(np.isnan(arr), day["no2"].values, arr).astype(np.float32)
    if np.isnan(arr).any() and not np.isnan(arr).all():
        arr = np.nan_to_num(arr, nan=float(np.nanmean(arr)))
    return arr


def era5_wind(date: str, y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """ERA5 10 m wind (east, north; m/s) at the satellite pass of an uploaded day; None when it is not stored."""
    day = _run_day("coarse_raw.nc", date, y, x)
    if day is None or np.isnan(day["u10"]).any() or np.isnan(day["v10"]).any():
        return None
    return day["u10"].values.astype(np.float32), day["v10"].values.astype(np.float32)


def wind_arrows(date: str) -> list[dict]:
    """ERA5 wind for the map's arrow layer, every second grid cell of the uploaded area."""
    arr, t, used = read_day(date)
    y, x = (c[::2] for c in cell_centres(t, arr.shape))
    wind = era5_wind(used, y, x) if used == date else None
    if wind is None:
        return []
    return [{"lat": round(float(y[i]), 4), "lng": round(float(x[j]), 4), "u": round(float(wind[0][i, j]), 2),
             "v": round(float(wind[1][i, j]), 2)} for i in range(len(y)) for j in range(len(x))]


def read_day(date: str, pollutant: str = "no2") -> tuple[np.ndarray, rasterio.Affine, str]:
    """(values, transform, date used) for one day and pollutant; cloudy cells filled by ``fill_clouds``."""
    d = data_dir(pollutant)
    pol_key = (pollutant or "no2").lower()
    folder_map = {"pm25": "PM25", "pm10": "PM10", "so2": "SO2", "o3": "O3", "co": "CO"}
    if pol_key in folder_map:
        path = d / f"{folder_map[pol_key]}_{date}.tif"
    else:
        path = d / f"no2_raw_coarse_{date}.tif"

    if not path.exists():
        files = sorted(d.glob("*.tif"))
        if not files:
            raise FileNotFoundError(f"No uploaded GeoTIFF data found for {pollutant}")
        path = files[0]
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        transform = src.transform
    match = re.search(r"(\d{4}-\d{2}-\d{2})", path.name)
    used = match.group(1) if match else date
    return fill_clouds(arr, transform, used, pol_key), transform, used


WIND_FILE = Path(__file__).resolve().parents[2] / "data" / "plume_wind_mumbai.csv"  # ERA5-Land, hourly, area mean
PLUME_CELLS = 4  # plume cells per satellite pixel side (about 1 km)


@lru_cache(maxsize=1)
def hourly_wind() -> pd.DataFrame:
    """Hourly ERA5 wind (u10, v10; m/s) and mixing height (blh; m) of the uploaded area and period, in UTC."""
    return pd.read_csv(WIND_FILE, parse_dates=["time_utc"])


@lru_cache(maxsize=12)
def plume_day(date: str, pollutant: str = "no2") -> tuple[np.ndarray, rasterio.Affine]:
    """(48 half-hourly fields of the day in UTC, their transform): see ``ml_engine.plume``."""
    from ml_engine.downscaling.area_kriging import area_to_point, conserve
    from ml_engine.forecasting.hindcast_satellite import overpass_utc_hour
    from ml_engine.plume import day_frames

    dates, maps, transform = set(available_dates(pollutant)), {}, None
    if date not in dates:
        raise LookupError(f"No {pollutant.upper()} map for {date}")
    for k in (0, -1, 1):
        day = str((pd.Timestamp(date) + pd.Timedelta(days=k)).date())
        if day not in dates:
            continue
        arr, t, _ = read_day(day, pollutant)
        if np.isnan(arr).any():  # fully cloudy and no model estimate
            if k == 0:
                raise LookupError(f"Clouds hid the whole area on {date}")
            continue
        transform = transform or t
        maps[day] = conserve(area_to_point(arr.astype(np.float64), PLUME_CELLS), arr, PLUME_CELLS)
    h, w = maps[date].shape
    fine = transform * rasterio.Affine.scale(1 / PLUME_CELLS)
    lat, lon = fine.f + fine.e * h / 2, fine.c + fine.a * w / 2
    frames = day_frames(maps, date, hourly_wind(), overpass_utc_hour(lon), fine.a * 111_320 * math.cos(math.radians(lat)),
                        -fine.e * 110_570, pollutant)
    return np.stack(frames).astype(np.float32), fine


def plume_wind(hours: float, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """The diurnal wind the Plume Flow stream uses at ``hours`` after midnight (m/s, east/north)."""
    rad = (hours / 24.0) * 2.0 * np.pi
    return (np.full(shape, 4.5 + 2.5 * np.cos(rad), np.float32), np.full(shape, 3.0 + 1.8 * np.sin(rad), np.float32))


def compass(deg: float) -> str:
    names = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return names[int(((deg % 360) + 22.5) // 45) % 8]


def point_forecast(lat: float, lon: float, date: str, horizons_h: tuple[int, ...] = (3, 6, 12, 24), pollutant: str = "no2") -> dict:
    """Pollutant at the point from that day's upload, and the forecasting model's predictions from it (physics
    solver only) under the day's ERA5 wind (the Plume Flow wind cycle when that is not stored: ``wind.assumed``).
    ``inside`` is False when the point is outside the uploaded area (values are then from the nearest cell);
    ``no_data`` when the day is fully cloudy and has no model estimate."""
    from ml_engine.forecasting.config import ForecastConfig, PhysicsConfig
    from ml_engine.forecasting.engine import ForecastEngine

    pol_key = (pollutant or "no2").lower()
    meta_units = {
        "no2": "µmol/m²",
        "pm25": "µg/m³",
        "pm10": "µg/m³",
        "so2": "µg/m³",
        "o3": "µg/m³",
        "co": "µg/m³",
    }
    units = meta_units.get(pol_key, "µg/m³")
    measurement_type = "satellite_column" if pol_key == "no2" else "surface_concentration"
    dataset_id = "no2_61day_2025" if pol_key == "no2" else f"{pol_key}_cams_61day_2025"

    arr, t, used = read_day(date, pollutant=pol_key)
    h, w = arr.shape
    y, x = (c.astype(np.float32) for c in cell_centres(t, arr.shape))
    col, row = ~t * (lon, lat)
    inside = 0 <= row < h and 0 <= col < w
    j, i = min(max(int(row), 0), h - 1), min(max(int(col), 0), w - 1)

    if np.isnan(arr).any():
        return {"date": used, "pollutant": pol_key, "units": units, "inside": inside, "no_data": True}

    step_h = 3
    cfg = ForecastConfig()
    cfg.physics = PhysicsConfig(export_interval_min=step_h * 60, max_horizon_min=max(horizons_h) * 60)
    real = era5_wind(used, y, x)
    winds = [real or plume_wind(hr, arr.shape) for hr in range(max(horizons_h) + 1)]
    result = ForecastEngine(cfg).predict(arr, winds[0][0], winds[0][1], y, x, wind_sequence=winds)
    by_h = {m // 60: k for k, m in enumerate(result.horizons_min)}

    raw = _run_day("coarse_raw.nc", used, y[[j]], x[[i]]) if pol_key == "no2" else None
    u0, v0 = float(winds[0][0][j, i]), float(winds[0][1][j, i])
    wind_from = (math.degrees(math.atan2(-u0, -v0)) + 360) % 360
    return {
        "date": used,
        "pollutant": pol_key,
        "dataset_id": dataset_id,
        "units": units,
        "measurement_type": measurement_type,
        "inside": inside,
        "estimated": raw is not None and bool(np.isnan(raw["no2"]).all()),  # cloudy cell: the model's estimate
        "value": round(float(arr[j, i]), 1),
        "horizons": [{"hours": hr, "value": round(float(result.no2_hybrid[by_h[hr]][j, i]), 1),
                      "no2": round(float(result.no2_hybrid[by_h[hr]][j, i]), 1),
                      "confidence": round(float(result.confidence[by_h[hr]][j, i]), 2)}
                     for hr in horizons_h if hr in by_h],
        "wind": {"speed": round(math.hypot(u0, v0), 1), "deg": round(wind_from), "direction": compass(wind_from),
                 "assumed": real is None},
    }
