"""The uploaded daily NO2 GeoTIFFs (backend/data/test_data), read the same way the Plume Flow endpoints read
them (``GET /downscale/dates``, ``GET /downscale/geotiff?timestamp=``), for the home page's pinpoint card and
the area reports."""

from __future__ import annotations

import itertools
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from app.services import latest_days


CLOUDY_ERROR = 27  # umol/m2, mean error of filled cells, real cloud shapes laid over clear days (28 partly cloudy, 27 overcast)
MAX_CELLS = 1_000_000  # of an uploaded raster; a day of a city has a few hundred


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


def _periods(pollutant: str = "no2") -> list[Path]:
    """The folder of the first uploaded period and those added later (subfolders such as ``2026``). Each NO2 folder has
    its own model run, so adding a period leaves the maps of the others as they are. Last, the days after them that
    ``latest_days`` fetched."""
    d, latest = data_dir(pollutant), latest_days.home() / (pollutant or "no2").upper()
    return [d, *sorted(p for p in d.glob("20*") if p.is_dir()), *([latest] if latest.is_dir() else [])]


def day_file(date: str, pollutant: str = "no2") -> Path | None:
    return next((f for d in _periods(pollutant) for f in d.glob(f"*_{date}.tif")), None)


def period_dir(date: str, pollutant: str = "no2") -> Path:
    """The folder that holds this day; the first one for a day that is in none."""
    path = day_file(date, pollutant)
    return path.parent if path else data_dir(pollutant)


def dataset_id(pollutant: str, date: str) -> str:
    """Id of the bundled dataset (``/historical/datasets``) with this day."""
    folder = period_dir(date, pollutant)
    period = "latest" if folder.parent == latest_days.home() else "50day_2026" if folder.name == "2026" else "61day_2025"
    return f"no2_{period}" if pollutant == "no2" else f"{pollutant}_cams_{period}"


MIN_STATIONS = 10  # of Mumbai's about 25, for a day to open on


def default_date(pollutant: str = "no2") -> str | None:
    """The day the pages open on: the newest of which the satellite saw at least half (the cloudy rest of it is estimated) and
    that CPCB stations measured too. Their readings come days later: without any in the last week, the newest half-clear day."""
    from ml_engine.report.station_hours import readings_of

    dates = available_dates(pollutant)
    clear = (d for d in reversed(dates) if cloudy(pollutant, d).mean() <= 0.5)
    newest = next(clear, dates[-1] if dates else None)
    if newest is None:
        return None
    week = str((pd.Timestamp(newest) - pd.Timedelta(days=7)).date())
    days = itertools.chain([newest], itertools.takewhile(lambda d: d >= week, clear))
    return next((d for d in days if len(readings_of(d)) >= MIN_STATIONS), newest)


def available_dates(pollutant: str = "no2") -> list[str]:
    found = (re.search(r"(\d{4}-\d{2}-\d{2})", f.name) for d in _periods(pollutant) for f in d.glob("*.tif"))
    return sorted({m.group(1) for m in found if m})


def covers(bbox: tuple[float, float, float, float]) -> bool:
    """Whether the centre of (west, south, east, north) lies in the uploaded NO2 area."""
    files = sorted(data_dir().glob("*.tif"))
    if not files:
        return False
    with rasterio.open(files[0]) as src:
        b = src.bounds
    return b.left <= (bbox[0] + bbox[2]) / 2 <= b.right and b.bottom <= (bbox[1] + bbox[3]) / 2 <= b.top


@lru_cache(maxsize=48)
def _stored_day(name: str, date: str):
    """One day of a file of the model run on the uploaded NO2 days, shared by all requests: do not change it. LookupError
    without that run or day, which is not remembered."""
    import xarray as xr

    from ml_engine.service import _files_run_dir

    path = _files_run_dir(period_dir(date)) / name
    if not path.exists():
        raise LookupError(f"No stored {name} for {date}")
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        if date not in ds.time.dt.strftime("%Y-%m-%d").values:
            raise LookupError(f"{date} is not in {name}")
        return ds.sel(time=date).squeeze().load()


def _run_day(name: str, date: str, y: np.ndarray, x: np.ndarray):
    """``_stored_day`` at the cell centres ``y``/``x`` (a copy); None without that run or day."""
    try:
        return _stored_day(name, date).sel(y=y, x=x, method="nearest")
    except LookupError:
        return None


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


def fine_day(date: str) -> tuple[np.ndarray, rasterio.Affine] | None:
    """The day's NO2 column (umol/m2) on the ~250 m grid, made by the three-model ensemble; None without a stored run."""
    try:
        day = _stored_day("no2_column_fine.nc", date)["no2_column_fine"]
    except LookupError:
        return None
    x, y = day.x.values, day.y.values
    dx, dy = (x[-1] - x[0]) / (len(x) - 1), (y[-1] - y[0]) / (len(y) - 1)
    return day.values.astype(np.float32), rasterio.Affine(dx, 0, x[0] - dx / 2, 0, dy, y[0] - dy / 2)


def as_tif(arr: np.ndarray, t: rasterio.Affine) -> bytes:
    with rasterio.MemoryFile() as mem:
        with mem.open(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype="float32", crs="EPSG:4326",
                      transform=t, nodata=math.nan) as dst:
            dst.write(arr.astype(np.float32), 1)
        return mem.read()


def layer(date: str, pollutant: str, kind: str) -> tuple[np.ndarray, rasterio.Affine]:
    """A layer of the home map: "raw" (as observed, clouds are NaN), "filled" (clouds estimated) or "fine" (NO2 at
    ~250 m). LookupError when the day has none."""
    if date not in available_dates(pollutant):
        raise LookupError(f"No {pollutant} map for {date}")
    if kind == "fine":
        fine = fine_day(date) if pollutant == "no2" else None
        if fine is None:
            raise LookupError(f"No fine {pollutant} map for {date}")
        return fine
    arr, t, _ = read_day(date, pollutant)
    return (np.where(cloudy(pollutant, date), np.nan, arr) if kind == "raw" else arr), t


def process(content: bytes, name: str) -> dict:
    """What the page shows for an uploaded daily GeoTIFF: the raster as it is, its clouds filled, and the ~250 m map.
    The stored model run answers for the bundled NO2 days; for other files there is only a simple neighbour fill,
    because the fine map needs that day's weather and land use. ValueError for a file that is no such raster."""
    from ml_engine.grid import fill_nan_nearest

    try:
        # GTiff only: other formats can name files and web addresses that GDAL would then open
        with rasterio.MemoryFile(content) as mem, mem.open(driver="GTiff") as src:
            if src.width * src.height > MAX_CELLS:
                raise ValueError(f"The raster is too large (more than {MAX_CELLS:,} cells).")
            raw, t = src.read(1, masked=True).astype(np.float32).filled(np.nan), src.transform
    except rasterio.errors.RasterioError as exc:
        raise ValueError("This file could not be read as a GeoTIFF.") from exc
    raw = np.where(np.isfinite(raw), raw, np.nan)
    gaps = np.isnan(raw)
    match = re.search(r"\d{4}-\d{2}-\d{2}", name)
    date = match.group() if match else None
    known = False
    if date in available_dates():
        observed = np.where(cloudy("no2", date), np.nan, read_day(date)[0])
        known = observed.shape == raw.shape and np.array_equal(observed, raw, equal_nan=True)
    fine = fine_day(date) if known else None
    if fine is not None:
        filled, method = read_day(date)[0], "model"
    elif gaps.all():
        filled, method = None, "none"
    else:
        filled, method = (fill_nan_nearest(raw) if gaps.any() else raw), "neighbours" if gaps.any() else "clear"
    return {"raw": raw, "filled": filled, "fine": fine[0] if fine else None, "transform": t,
            "fine_transform": fine[1] if fine else None, "method": method, "date": date, "is_no2": known,
            "cloud_percent": round(float(gaps.mean()) * 100, 1)}


def cloudy(pollutant: str, date: str) -> np.ndarray:
    """Cells without a satellite value that day, which ``read_day`` fills."""
    with rasterio.open(day_file(date, pollutant)) as src:
        return np.isnan(src.read(1))


def era5_wind(date: str, y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """ERA5 10 m wind (east, north; m/s) at the satellite pass of an uploaded day; None when it is not stored."""
    day = _run_day("coarse_raw.nc", date, y, x)
    if day is None or np.isnan(day["u10"]).any() or np.isnan(day["v10"]).any():
        return None
    return day["u10"].values.astype(np.float32), day["v10"].values.astype(np.float32)


def day_wind(date: str, y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The day's ERA5 wind; still air when it is not stored, never a made-up wind."""
    still = np.zeros((len(y), len(x)), np.float32)
    return era5_wind(date, y, x) or (still, still)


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
    pol_key = (pollutant or "no2").lower()
    path = day_file(date, pol_key)
    if path is None:
        files = sorted(data_dir(pol_key).glob("*.tif"))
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
    bundled, latest = pd.read_csv(WIND_FILE, parse_dates=["time_utc"]), latest_days.home() / "wind.csv"
    if not latest.exists():
        return bundled
    after = pd.read_csv(latest, parse_dates=["time_utc"])  # forecast-model wind
    return pd.concat([bundled, after[after["time_utc"] > bundled["time_utc"].max()]], ignore_index=True)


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
        "dataset_id": dataset_id(pol_key, used),
        "units": units,
        "measurement_type": measurement_type,
        "inside": inside,
        "preliminary": used in latest_days.preliminary(pol_key),
        "estimated": raw is not None and bool(np.isnan(raw["no2"]).all()),  # cloudy cell: the model's estimate
        "value": round(float(arr[j, i]), 1),
        "horizons": [{"hours": hr, "value": round(float(result.no2_hybrid[by_h[hr]][j, i]), 1),
                      "no2": round(float(result.no2_hybrid[by_h[hr]][j, i]), 1),
                      "confidence": round(float(result.confidence[by_h[hr]][j, i]), 2)}
                     for hr in horizons_h if hr in by_h],
        "wind": {"speed": round(math.hypot(u0, v0), 1), "deg": round(wind_from), "direction": compass(wind_from),
                 "assumed": real is None},
    }
