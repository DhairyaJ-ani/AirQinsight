"""Programmatic entry points for the web backend (FastAPI services call these instead of the CLI).

* ``generate_map``  -> ``GET /api/v1/downscale/map``: 250 m ground-level NO2 map for an area and date.
* ``forecast_point`` -> ``GET /api/v1/trends/predict``: NO2 and wind at a point over the next hours.

Both are blocking (Earth Engine download + model fitting take ~1-2 min for a new area); call them via
``await asyncio.to_thread(...)`` from async endpoints. Runs are cached on disk per (area, period, product),
so repeated requests for the same area and dates return immediately.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import math
import os
import threading
from datetime import date as date_cls
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .calibration import CALIBRATION_FILE, calibration_for
from .cities import city_bbox, city_table
from .config import PRETRAINED_SURFACE_MODEL, DispersionConfig, PipelineConfig
from .dispersion import AdvectionDiffusionSolver
from .grid import GridSpec, upsample_bilinear
from .pipeline import NO2Pipeline

log = logging.getLogger(__name__)

RUNS_ROOT = Path(os.environ.get("ML_ENGINE_RUNS_DIR", "outputs/runs"))
WINDOW_DAYS = 30  # history the gap-filler and downscaler learn from for each requested date
OFFL_LAG_DAYS = 12  # reprocessed S5P lags ~10 days; newer dates use the near-real-time product
POINT_HALF_SIZE_DEG = 0.12  # forecast area around a point that falls outside every known city
MIN_RUN_SIZE_DEG = 0.15  # smaller areas hold too few satellite pixels to fit the models on
RUN_FORMAT = 4  # bump when run outputs change (3: fixed Sentinel-2 layers; 4: kriged gaps and fine column)
WEATHER_LAG_DAYS = 6  # ERA5-Land weather reaches Earth Engine ~5-6 days late; newer dates cannot be mapped
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(key: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


def latest_date() -> pd.Timestamp:
    """Most recent day with complete inputs (weather is the last to arrive)."""
    return pd.Timestamp.today().normalize() - timedelta(days=WEATHER_LAG_DAYS)


def _parse_date(value: str | date_cls | None) -> pd.Timestamp:
    """Requested day, moved back to ``latest_date()`` when its weather data is not published yet."""
    if value is None:
        return latest_date()
    ts = pd.Timestamp(value)
    day = (ts.tz_localize(None) if ts.tzinfo else ts).normalize()
    if day > latest_date():
        log.info("No weather data for %s yet; using %s", day.date(), latest_date().date())
        return latest_date()
    return day


def _product(day: pd.Timestamp) -> str:
    return "OFFL" if (pd.Timestamp.today().normalize() - day).days > OFFL_LAG_DAYS else "NRTI"


@functools.lru_cache(maxsize=1)
def _model_tag() -> str:
    """The model's contents, not its file time, so that a stored run is found on every computer."""
    return hashlib.sha1(PRETRAINED_SURFACE_MODEL.read_bytes()).hexdigest() if PRETRAINED_SURFACE_MODEL.exists() else ""


def _run_dir(bbox: tuple[float, float, float, float], day: pd.Timestamp, source: str = "gee",
             stations_csv: str | None = None, use_ensemble: bool = True) -> Path:
    """Where the run for this area, day and inputs lives (cache key)."""
    start = day - timedelta(days=WINDOW_DAYS - 1)
    bbox = tuple(round(float(v), 3) for v in bbox)
    model_tag = _model_tag()
    calibration = calibration_for(bbox)
    key = hashlib.sha1(json.dumps([RUN_FORMAT, bbox, str(start.date()), str(day.date()), _product(day), source,
                                   model_tag, stations_csv, use_ensemble,
                                   *([calibration["factor"]] if calibration else [])]).encode()).hexdigest()[:16]
    return RUNS_ROOT / key


def _run(bbox: tuple[float, float, float, float], day: pd.Timestamp, ee_project: str | None,
         source: str = "gee", stations_csv: str | None = None,
         use_ensemble: bool = True) -> Path:
    """Run (or reuse) the pipeline for the WINDOW_DAYS ending on ``day``; returns the run directory."""
    start = day - timedelta(days=WINDOW_DAYS - 1)
    product = _product(day)
    bbox = tuple(round(float(v), 3) for v in bbox)
    run_dir = _run_dir(bbox, day, source, stations_csv, use_ensemble)
    key = run_dir.name
    with _lock_for(key):
        if (run_dir / "report.json").exists():
            return run_dir
        cfg = PipelineConfig(bbox=bbox, start_date=str(start.date()), end_date=str(day.date()),
                             output_dir=run_dir, model_dir=run_dir / "models", s5p_product=product)
        if source == "gee" and PRETRAINED_SURFACE_MODEL.exists():
            cfg.surface_model_path = PRETRAINED_SURFACE_MODEL
        log.info("ML engine run %s: bbox=%s %s..%s (%s) ensemble=%s",
                 key, bbox, start.date(), day.date(), product, use_ensemble)
        NO2Pipeline(cfg).run(source=source, stations_csv=stations_csv,
                             ee_project=ee_project, use_ensemble=use_ensemble)
    return run_dir


def _files_run_dir(input_dir: str | Path) -> Path:
    """Cache location of the run on a folder of daily GeoTIFFs (keyed by file names and sizes), or the run
    its ``run.txt`` names (the latest days: ``app.services.latest_days``)."""
    named = Path(input_dir) / "run.txt"
    if named.exists():
        return RUNS_ROOT / named.read_text().strip()
    files = sorted(Path(input_dir).glob("*.tif"))
    model_tag = _model_tag()
    key = hashlib.sha1(json.dumps([RUN_FORMAT, "files-ensemble", [(f.name, f.stat().st_size) for f in files],
                                   model_tag, CALIBRATION_FILE.read_text()]).encode()).hexdigest()[:16]
    return RUNS_ROOT / f"files_{key}"


def _run_files(input_dir: str | Path, ee_project: str | None) -> Path:
    """Run (or reuse) the pipeline on uploaded daily GeoTIFFs (``--source files``); returns the run directory.
    The area and dates come from the files; weather and land use from Earth Engine."""
    run_dir = _files_run_dir(input_dir)
    with _lock_for(run_dir.name):
        if (run_dir / "report.json").exists():
            return run_dir
        cfg = PipelineConfig(output_dir=run_dir, model_dir=run_dir / "models")
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        if PRETRAINED_SURFACE_MODEL.exists():
            cfg.surface_model_path = PRETRAINED_SURFACE_MODEL
        log.info("ML engine run %s on uploaded files in %s", run_dir.name, input_dir)
        NO2Pipeline(cfg).run(source="files", input_dir=str(input_dir), ee_project=ee_project)
    return run_dir


def stored_run(bbox: tuple[float, float, float, float], day: pd.Timestamp, source: str = "gee") -> Path | None:
    """The finished run ``_run`` would use for this area and day, without computing anything."""
    run_dir = _run_dir(bbox, day, source)
    return run_dir if (run_dir / "report.json").exists() else None


def cached_runs(bbox: tuple[float, float, float, float], day: pd.Timestamp,
                min_overlap: float = 0.5) -> list[tuple[Path, str]]:
    """Stored runs covering at least ``min_overlap`` of ``bbox``, best first, each with the day to use:
    runs whose window contains ``day`` first, then the runs whose last day is closest to it; of two runs of
    the same day, the one calibrated to CPCB stations, then the ensemble one."""
    w, s, e, n = bbox
    area = (e - w) * (n - s)
    found = []
    for report in RUNS_ROOT.glob("*/report.json") if area > 0 else []:
        try:
            run = json.loads(report.read_text())
            cfg = run["config"]
            rw, rs, re_, rn = cfg["bbox"]
            start, end = pd.Timestamp(cfg["start_date"]), pd.Timestamp(cfg["end_date"])
        except (OSError, KeyError, TypeError, ValueError):
            continue
        overlap = max(0.0, min(e, re_) - max(w, rw)) * max(0.0, min(n, rn) - max(s, rs)) / area
        if overlap < min_overlap:
            continue
        use = min(max(day, start), end)
        applied, current = run.get("pretrained_surface_model", {}).get("calibration"), calibration_for(cfg["bbox"])
        calibrated = (applied and applied["factor"]) == (current and current["factor"])
        found.append((0 if use == day else 1, abs((use - day).days), not calibrated, -overlap,
                      "ensemble_downscaler" not in run, report.parent, str(use.date())))
    found.sort(key=lambda f: f[:5])
    return [(run_dir, use) for *_, run_dir, use in found]


def generate_map(bbox: tuple[float, float, float, float] | None = None, date: str | date_cls | None = None,
                 city: str | None = None, ee_project: str | None = None, source: str = "gee",
                 stations_csv: str | None = None, use_ensemble: bool = True) -> dict:
    """250 m ground-level NO2 map for ``date`` (default: yesterday) over ``bbox`` or ``city``.

    Returns the day's GeoTIFF / GeoJSON paths, the full-period NetCDF, grid metadata and the accuracy
    figures of the models used. The downscaler is the three-model ensemble (XGBoost + Random Forest +
    LightGBM); ``use_ensemble=False`` gives the single XGBoost baseline.
    """
    if (bbox is None) == (city is None):
        raise ValueError("Pass exactly one of bbox or city")
    bbox = city_bbox(city) if city else tuple(bbox)
    day = _parse_date(date)
    run_dir = _run(bbox, day, ee_project or os.environ.get("EE_PROJECT"), source, stations_csv, use_ensemble)
    report = json.loads((run_dir / "report.json").read_text())
    daily = report["outputs"]["daily"].get(str(day.date()))
    if daily is None:
        raise RuntimeError(f"Run {run_dir} has no output for {day.date()}")
    fine = report["grids"]["fine"]
    pretrained = report.get("pretrained_surface_model", {})
    ds_report = report.get("ensemble_downscaler", {})
    ensemble_metrics: dict = {}
    if use_ensemble:
        ensemble_metrics = {
            "model_holdouts": ds_report.get("model_holdouts", {}),
            "validation_disagreement": ds_report.get("validation_disagreement"),
            "weights": ds_report.get("weights", {}),
        }
    return {
        "bbox": list(bbox),
        "date": str(day.date()),
        "crs": fine["crs"],
        "resolution_deg": fine["res"],
        "resolution_m": round(fine["res"] * 111_320 * math.cos(math.radians((bbox[1] + bbox[3]) / 2))),
        "surface_tif": daily["surface_tif"],
        "raw_tif": daily["raw_tif"],
        "gapfilled_tif": daily["gapfilled_tif"],
        "hazard_geojson": daily["hazard_geojson"],
        "surface_netcdf": report["outputs"]["surface_nc"],
        "units": "ug m-3",
        "s5p_product": report["config"]["s5p_product"],
        "ensemble": use_ensemble,
        "metrics": {
            "gapfill_holdout_r2": report["gapfill_holdout"]["all"]["r2"],
            "downscale_holdout_r2": downscale_holdout(report).get("r2"),
            "surface_model": pretrained.get("model"),
            "surface_model_validation": _pretrained_validation(),
            "calibration": pretrained.get("calibration"),
            "independent_test": pretrained.get("independent_test", {}).get("overall"),
        },
        "ensemble_metrics": ensemble_metrics,
        "run_dir": str(run_dir),
    }


def downscale_holdout(report: dict) -> dict:
    """Held-out-days accuracy of the run's downscaler (three-model ensemble, or XGBoost alone in older runs)."""
    ensemble = report.get("ensemble_downscaler")
    return ensemble["temporal_holdout_ensemble"] if ensemble else report["downscaler"]["temporal_holdout_coarse"]


def _pretrained_validation() -> dict | None:
    """Headline validation of the shipped national model (unseen cities / stations+dates / years)."""
    report_path = PRETRAINED_SURFACE_MODEL.with_name(PRETRAINED_SURFACE_MODEL.stem + "_report.json")
    if not report_path.exists():
        return None
    r = json.loads(report_path.read_text())
    sel = r["selected"]
    return {name: {"r2": ev["candidates"][sel]["overall"]["r2"], "rmse_ugm3": ev["candidates"][sel]["overall"]["rmse"],
                   "design": ev["design"]} for name, ev in r["evaluations"].items()}


def _area_for_point(lat: float, lon: float) -> tuple[float, float, float, float]:
    """Reuse the enclosing city's area (shared cache with map requests); otherwise a small box."""
    for row in city_table().sort_values("stations", ascending=False).itertuples():
        west, south, east, north = city_bbox(row.city)
        if west <= lon <= east and south <= lat <= north:
            return west, south, east, north
    h = POINT_HALF_SIZE_DEG
    return (lon - h, lat - h, lon + h, lat + h)


def run_area(bbox: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """The area to map for ``bbox``: itself, or for a neighbourhood the city (or box) around it."""
    west, south, east, north = bbox
    if min(east - west, north - south) >= MIN_RUN_SIZE_DEG:
        return bbox
    return _area_for_point((south + north) / 2, (west + east) / 2)


PHYSICS_SOLVERS = ("legacy", "improved")


def _advect_surface(surface: np.ndarray, u: np.ndarray, v: np.ndarray, fine: GridSpec, horizons_h: list[int],
                    step_h: int, solver: str) -> dict[int, np.ndarray]:
    """Surface map advected to each horizon (hours) with one constant wind: ``{horizon_h: (H, W) field}``.

    ``legacy`` is the original ``dispersion.AdvectionDiffusionSolver`` (bilinear, rescale-free). ``improved`` is
    ``forecasting.physics.ImprovedPhysicsSolver`` with its NO2 defaults. Both use the same wind, diffusivity and
    lifetime; they differ in numerics and in the mass handling at each export frame.
    """
    if solver == "legacy":
        fc = AdvectionDiffusionSolver(fine, DispersionConfig(horizons_h=tuple(float(h) for h in horizons_h))).forecast(
            surface, u, v)
        return {h: fc.sel(horizon_h=float(h)).values for h in horizons_h}
    if solver == "improved":
        from .forecasting.config import PhysicsConfig
        from .forecasting.physics import ImprovedPhysicsSolver

        dx, dy = fine.pixel_size_m()
        cfg = PhysicsConfig(export_interval_min=step_h * 60, max_horizon_min=max(horizons_h) * 60)
        frames = dict(ImprovedPhysicsSolver(fine.height, fine.width, dx, dy, cfg).forecast_frames(
            np.asarray(surface, dtype=np.float64), [(u, v)]))
        return {h: frames[h * 60] for h in horizons_h}
    raise ValueError(f"solver must be one of {PHYSICS_SOLVERS}, got {solver!r}")


def forecast_point(lat: float, lon: float, hours: int, date: str | date_cls | None = None, step_h: int = 3,
                   ee_project: str | None = None, source: str = "gee", solver: str = "legacy") -> dict:
    """NO2 (ug/m^3) and wind at (lat, lon) every ``step_h`` hours up to ``hours`` ahead of ``date``'s map.

    The day's 250 m surface map is advected with that day's ERA5 overpass-hour wind by the physics solver
    (advection + eddy diffusion + chemical decay, persistent emissions). ``solver`` picks the implementation:
    ``"legacy"`` (default, unchanged) or ``"improved"`` (see ``_advect_surface``); the improved solver is
    not yet validated from satellite-derived maps, so it is opt-in. ``wind_direction`` follows the
    meteorological convention (degrees the wind blows *from*). ``confidence`` is indicative: the shipped
    model's median day-to-day correlation at unseen stations, decaying with lead time (e-folding 24 h).
    """
    if hours <= 0 or hours % step_h:
        raise ValueError(f"hours must be a positive multiple of {step_h}")
    if solver not in PHYSICS_SOLVERS:
        raise ValueError(f"solver must be one of {PHYSICS_SOLVERS}, got {solver!r}")
    day = _parse_date(date)
    bbox = _area_for_point(lat, lon)
    run_dir = _run(bbox, day, ee_project or os.environ.get("EE_PROJECT"), source)
    report = json.loads((run_dir / "report.json").read_text())
    fine = GridSpec(**report["grids"]["fine"])
    factor = report["config"]["refine_factor"]

    surface = xr.load_dataset(run_dir / "no2_surface_fine.nc", engine="h5netcdf")["no2_surface"].sel(
        time=str(day.date())).squeeze()
    coarse = xr.load_dataset(run_dir / "coarse_raw.nc", engine="h5netcdf").sel(time=str(day.date())).squeeze()
    u = upsample_bilinear(coarse["u10"].values.astype(np.float64), factor)
    v = upsample_bilinear(coarse["v10"].values.astype(np.float64), factor)
    horizons = list(range(step_h, hours + 1, step_h))
    fields = _advect_surface(surface.values, u, v, fine, horizons, step_h, solver)

    row, col, inside = fine.index_of(np.array([lon]), np.array([lat]))
    if not inside[0]:
        raise ValueError("Point lies outside the modelled area")
    r, c = int(row[0]), int(col[0])
    speed = float(np.hypot(u[r, c], v[r, c]))
    wind_from = float((math.degrees(math.atan2(-u[r, c], -v[r, c])) + 360) % 360)
    base_skill = _base_temporal_skill()
    predictions = [{
        "hour": h,
        "no2_concentration": round(float(fields[h][r, c]), 2),
        "wind_speed": round(speed, 2),
        "wind_direction": round(wind_from, 1),
        "confidence": round(max(0.0, base_skill * math.exp(-h / 24.0)), 2),
    } for h in horizons]
    return {"lat": lat, "lon": lon, "hours": hours, "base_date": str(day.date()), "solver": solver,
            "current_no2": round(float(surface.values[r, c]), 2), "predictions": predictions}


def _base_temporal_skill() -> float:
    report_path = PRETRAINED_SURFACE_MODEL.with_name(PRETRAINED_SURFACE_MODEL.stem + "_report.json")
    try:
        r = json.loads(report_path.read_text())
        return float(r["evaluations"]["unseen_cities"]["candidates"][r["selected"]]["median_within_station_r"])
    except (OSError, KeyError, ValueError):
        return 0.5
