"""What-if simulation on the stored ground-level NO₂ map of a day (simulator page and chat)."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from app.agent.translations import translate
from app.models.simulator import SimulatorRunRequest
from app.services import upload_data
from ml_engine import service
from ml_engine.grid import GridSpec
from ml_engine.report import station_check
from ml_engine.report.analysis import people_per_cell
from ml_engine.report.texts import SOURCE
from ml_engine.simulator import ScenarioSimulator, SimulationScenario
from ml_engine.simulator.impact import NAAQS_24H
from ml_engine.xai.surface_shap import explain_hotspots, summary

log = logging.getLogger("simulator.service")


def _parse_bbox(bbox: str) -> tuple[float, float, float, float]:
    try:
        w, s_, e, n = (float(v) for v in bbox.split(","))
        return w, s_, e, n
    except ValueError:
        return 72.77, 18.88, 73.12, 19.32


def _grid_positions(nodes, bounds: tuple[float, float, float, float], H: int, W: int) -> dict[str, tuple[int, int]]:
    """(row, col) of each node that has [lat, lon] coordinates inside ``bounds`` (rows run north to south)."""
    west, south, east, north = bounds
    out: dict[str, tuple[int, int]] = {}
    for node in nodes:
        if not node.coordinates or len(node.coordinates) < 2:
            continue
        lat, lon = float(node.coordinates[0]), float(node.coordinates[1])
        if not (west <= lon <= east and south <= lat <= north):
            continue
        row = int(min(H - 1, (north - lat) / (north - south) * H))
        col = int(min(W - 1, (lon - west) / (east - west) * W))
        out[node.id] = (row, col)
    return out


def _find_run(target_date: str, bbox: tuple[float, float, float, float]) -> tuple[Path, str]:
    """(run directory, date) of the stored map of ``bbox`` for the day; LookupError when there is none."""
    try:
        day = pd.Timestamp(target_date).normalize()
    except ValueError:
        raise LookupError(f"Invalid date: {target_date}") from None
    date = str(day.date())
    runs = [run for run, use in service.cached_runs(bbox, day) if use == date]
    if not runs:
        raise LookupError(f"No ground-level NO₂ map is stored for this area on {date}.")
    # the map of the uploaded days first: the same one the area reports use
    return min(runs, key=lambda r: not r.name.startswith("files_")), date


@lru_cache(maxsize=16)
def _load_surface_map(run_dir: Path, date: str) -> tuple[np.ndarray, GridSpec, bool, np.ndarray | None]:
    """(ground-level NO2 in µg/m³, its grid, estimated, residents per cell) of a stored map.

    ``estimated``: clouds hid the whole area, so the map rests on the pipeline's gap-filled column only.
    Residents are None when the run has no population map. Shared by all requests, so the arrays cannot be changed."""
    with xr.open_dataset(run_dir / "coarse_raw.nc", engine="h5netcdf") as raw:
        estimated = not np.isfinite(raw["no2"].sel(time=date).values).any()
    with xr.open_dataset(run_dir / "no2_surface_fine.nc", engine="h5netcdf") as ds:
        field = ds["no2_surface"].sel(time=date).squeeze().values.astype(np.float32)
    grid = GridSpec(**json.loads((run_dir / "report.json").read_text())["grids"]["fine"])
    people = None
    if (run_dir / "static_fine.nc").exists():
        with xr.open_dataset(run_dir / "static_fine.nc", engine="h5netcdf") as static:
            if "population" in static:
                people = people_per_cell(static, grid)
    for shared in (field, people):
        if isinstance(shared, np.ndarray):
            shared.flags.writeable = False
    return field, grid, estimated, people


def _map_drivers(run_dir: Path, date: str, simulated: np.ndarray, points: list[tuple[float, float]]) -> dict[str, Any] | None:
    """SHAP drivers of the day's map at its hotspots and ``points``, with their simulated values; None when it cannot be explained."""
    try:
        explained = explain_hotspots(run_dir, date, points=tuple(points))
    except Exception:  # noqa: BLE001 - the simulation is still useful without its explanation
        log.warning("No drivers for %s on %s", run_dir.name, date, exc_info=True)
        return None
    return {**explained, "hotspots": [
        {**h, "simulated_value": round(float(simulated[tuple(h["cell"])]), 1),
         "source_labels": [SOURCE["en"][s] for s in h["sources"]], "summary": summary(h, explained["base_value"])}
        for h in explained["hotspots"]]}


def simulate(body: SimulatorRunRequest) -> dict[str, Any]:
    """The ``/simulator/run`` response: the scenario applied to the day's stored map, or ``status: "no_data"``."""
    # 1. Build scenario object
    node_override_dict = {no.id: no.emission_factor for no in body.node_overrides}
    scenario = SimulationScenario(
        name=body.preset_id.replace("_", " ").title() if body.preset_id else "Custom Intervention",
        wind_speed_factor=body.wind_speed_factor,
        wind_direction_delta_deg=body.wind_direction_delta_deg,
        temperature_delta_c=body.temperature_delta_c,
        humidity_pct=body.humidity_pct,
        rainfall_mm_h=body.rainfall_mm_h,
        blh_factor=body.blh_factor,
        traffic_emission_factor=body.traffic_emission_factor,
        industrial_emission_factor=body.industrial_emission_factor,
        power_plant_emission_factor=body.power_plant_emission_factor,
        construction_emission_factor=body.construction_emission_factor,
        background_emission_factor=body.background_emission_factor,
        node_overrides=node_override_dict,
        preset_id=body.preset_id,
    )

    # 2. Ground-level NO2 map of the day (never the satellite column, never an invented field)
    resolved_date = body.observation_date or "2025-11-05"
    try:
        run_dir, map_date = _find_run(resolved_date, _parse_bbox(body.bbox))
    except LookupError as exc:
        return {"status": "no_data", "region_name": body.region_name, "observation_date": resolved_date,
                "message": str(exc)}
    base_field, grid, estimated, people = _load_surface_map(run_dir, map_date)
    bounds, (dx, dy) = tuple(float(v) for v in grid.bbox), grid.pixel_size_m()
    H, W = base_field.shape

    # The day's ERA5 wind at the satellite overpass (~13:30 local)
    wind_u, wind_v = upload_data.day_wind(map_date, grid.y, grid.x)

    # Facilities at their real map positions on the simulation grid
    facility_positions = _grid_positions(body.node_overrides, bounds, H, W)

    # 3. Execute atmospheric physics simulation
    simulator = ScenarioSimulator()
    c_base, c_sim, impact = simulator.run_scenario(
        c0=base_field,
        wind_u=wind_u,
        wind_v=wind_v,
        scenario=scenario,
        hours=4,
        dx=dx,
        dy=dy,
        facility_positions=facility_positions,
        population_grid=people,
    )

    result = impact.to_dict()
    # The map reads too low on high days, so its "0 residents above the limit" must not stand alone
    measured = station_check.measured(map_date, bounds)
    above = [f"{name} {value:.0f}" for name, value in measured if value > NAAQS_24H]
    result["stations_above"] = above
    if above:
        result["executive_summary"] += (f"\nBefore any change, {len(above)} of {len(measured)} CPCB station(s) measured more than the limit that day: "
                                        f"{', '.join(above[:4])} µg/m³. The map reads too low on such days, so its count of residents misses people.")
    result["executive_summary"] = translate(result["executive_summary"], body.language)
    return {
        "status": "success",
        "region_name": body.region_name,
        "observation_date": resolved_date,
        "estimated": estimated,
        "grid_shape": [H, W],
        "bounds": list(bounds),
        "baseline_grid": np.round(c_base.astype(float), 1).tolist(),
        "simulated_grid": np.round(c_sim.astype(float), 1).tolist(),
        "impact": result,
        "drivers": _map_drivers(run_dir, map_date, c_sim, body.points),
    }
