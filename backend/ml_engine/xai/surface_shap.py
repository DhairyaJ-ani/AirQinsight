"""Exact TreeSHAP values of the ground-level NO2 model, for the hotspots of a stored map.

The model inputs of the day are rebuilt from the run's own files, and the rebuilt map must equal the stored
one: an explanation is only given for the map the user sees. SHAP values are additive, so the model's 30
inputs are summed into a few readable drivers (correlated inputs such as column and column / mixing height
would otherwise split one effect over several bars).

The values say what the model relied on. They are not measured emission shares.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path, PureWindowsPath  # reads the paths of runs made on Windows and on a Mac
from threading import Lock

import numpy as np
import pandas as pd
import xarray as xr
import xgboost as xgb

from ..config import PRETRAINED_SURFACE_MODEL
from ..grid import GridSpec
from ..report.analysis import _hotspots, _stations, area_cells
from ..report.texts import DRIVER
from ..surface import SurfaceFeatureBuilder, SurfaceModel

# driver -> (inputs, the input that colours the beeswarm); "<name>_s2" / "_s6" are neighbourhood means of <name>
GROUPS = {
    "satellite": (("column", "pbl_conc", "pbl_conc_anom", "pbl_conc_mean", "co", "sat_imputed"), "pbl_conc"),
    "roads": (("road_density",), "road_density_s6"),
    "urban": (("ghsl_built", "built_up", "night_lights"), "night_lights_s6"),
    "population": (("population",), "population_s6"),
    "power_plants": (("power_plants",), "power_plants"),
    "wind": (("u10", "v10", "wind_speed"), "wind_speed"),
    "mixing": (("blh", "sshf"), "blh"),
    "weather": (("t2m", "sp", "ssrd", "tp"), "t2m"),
    "calendar": (("day_of_week", "weekend"), "day_of_week"),
    "terrain": (("elevation", "slope", "ndvi"), "elevation"),
}
BEESWARM_CELLS = 150


def _group_of(feature: str) -> str:
    base = feature.removesuffix("_s2").removesuffix("_s6")
    return next(g for g, (inputs, _) in GROUPS.items() if base in inputs)


def _load(run_dir: Path, name: str) -> xr.Dataset:
    return xr.load_dataset(run_dir / name, engine="h5netcdf").drop_vars("spatial_ref", errors="ignore")


_one_at_a_time = Lock()  # pages that ask for the same day together wait for one computation


@lru_cache(maxsize=16)  # about 8 MB a day
def _day(run_dir: Path, date: str) -> tuple:
    """(grid, its static maps, the model's inputs, NO2 map, base value, SHAP values per group) of a whole day: about 5 seconds."""
    report = json.loads((run_dir / "report.json").read_text())
    if PureWindowsPath(report.get("pretrained_surface_model", {}).get("source", "")).name != PRETRAINED_SURFACE_MODEL.name:
        raise LookupError("This map was not made by the pre-trained ground-level model.")
    model = SurfaceModel.load(PRETRAINED_SURFACE_MODEL)
    if model.kind != "xgb":
        raise LookupError(f"No SHAP values for a {model.kind} model.")

    static, filled = _load(run_dir, "static_fine.nc"), _load(run_dir, "coarse_gapfilled.nc")
    builder = SurfaceFeatureBuilder(static, _load(run_dir, "coarse_raw.nc"), filled["no2"],
                                    _load(run_dir, "no2_column_fine.nc")["no2_column_fine"],
                                    int(report["config"]["refine_factor"]), filled["fill_flag"])
    arrays = builder.day_arrays(int(builder.times.get_loc(pd.Timestamp(date))))
    x = np.stack([arrays[n].ravel() for n in model.input_features], axis=1)
    surface = _load(run_dir, "no2_surface_fine.nc")["no2_surface"].sel(time=date).values.astype(np.float64)
    factor = report["pretrained_surface_model"].get("calibration", {}).get("factor", 1.0)
    if not np.allclose(np.clip(model.predict_matrix(x), 0, None) * factor, surface.ravel(), atol=0.05):
        raise LookupError("The stored map was made with another version of the model.")

    # one column per input, then the base value: the model's average prediction in training. The city's CPCB
    # factor scales every term alike, so the values still add up to the map.
    shap = model.model.get_booster().predict(xgb.DMatrix(x), pred_contribs=True).astype(np.float64) * factor
    base = float(shap[0, -1])
    keys = [_group_of(n) for n in model.input_features]
    groups = {g: shap[:, [i for i, k in enumerate(keys) if k == g]].sum(axis=1) for g in GROUPS if g in keys}
    return GridSpec(**report["grids"]["fine"]), static, arrays, surface, base, groups


@lru_cache(maxsize=32)
def explain_hotspots(run_dir: Path, date: str, area: tuple[float, float, float, float] | None = None,
                     points: tuple[tuple[float, float], ...] = ()) -> dict:
    """Drivers of the map of ``date`` at its main hotspots (those within ``area`` if given), and over the whole map.

    ``points``: more (lat, lon) places to explain; they follow the hotspots, each with its index as ``point``.
    Points outside the map are left out.
    Raises LookupError when the stored map cannot be explained (other model kind, or a map this model did not make).
    The result is cached and shared: do not modify it."""
    with _one_at_a_time:
        grid, static, arrays, surface, base, groups = _day(run_dir, date)
    mean_abs = {g: float(np.abs(v).mean()) for g, v in groups.items()}
    order = sorted(groups, key=mean_abs.get, reverse=True)

    places = _hotspots(surface, grid, static, _stations(), cells=area_cells(grid, area))
    for i, (lat, lon) in enumerate(points):
        rows, cols, inside = grid.index_of(np.array([lon]), np.array([lat]))
        if inside[0]:
            r, c = int(rows[0]), int(cols[0])
            [place] = _hotspots(surface, grid, static, _stations(), n=1, cells=(slice(r, r + 1), slice(c, c + 1)))
            places.append({**place, "rank": len(places) + 1, "point": i})
    hotspots = []
    for h in places:
        rows, cols, _ = grid.index_of(np.array([h["lon"]]), np.array([h["lat"]]))
        cell = int(rows[0]) * grid.width + int(cols[0])
        total = sum(abs(v[cell]) for v in groups.values()) or 1.0
        drivers = sorted(({"key": g, "label": DRIVER["en"][g], "shap": round(float(v[cell]), 2),
                           "percentage": round(abs(float(v[cell])) / total * 100, 1)} for g, v in groups.items()),
                         key=lambda d: -abs(d["shap"]))
        hotspots.append({"rank": h["rank"], "near": h["near"], "lat": h["lat"], "lon": h["lon"],
                         "cell": [int(rows[0]), int(cols[0])], "value": round(float(surface.flat[cell]), 1),
                         "sources": h["sources"], "drivers": drivers, "point": h.get("point")})

    sample = np.linspace(0, surface.size - 1, BEESWARM_CELLS).astype(int)
    beeswarm = []
    for g in order:
        values = arrays[GROUPS[g][1]].ravel()[sample]
        rank = pd.Series(values).rank(pct=True).to_numpy()  # low (0) to high (1) input value
        beeswarm.append({"key": g, "label": DRIVER["en"][g],
                         "points": [[round(float(s), 2), round(float(r), 2)] for s, r in zip(groups[g][sample], rank)]})
    return {
        "base_value": round(base, 1),
        "hotspots": hotspots,
        "importance": [{"key": g, "label": DRIVER["en"][g], "mean_abs": round(mean_abs[g], 2)} for g in order],
        "beeswarm": beeswarm,
    }


def summary(hotspot: dict, base_value: float) -> str:
    """One or two plain sentences on the main drivers of one hotspot."""
    diff = hotspot["value"] - base_value
    listed = lambda ds: ", ".join(f"{d['label'][0].lower()}{d['label'][1:]} ({d['shap']:+.1f})" for d in ds)  # noqa: E731
    up = [d for d in hotspot["drivers"] if d["shap"] > 0][:3]
    down = [d for d in hotspot["drivers"] if d["shap"] < 0][:2]
    text = (f"Near {hotspot['near']} the model estimates {hotspot['value']:.1f} µg/m³, {abs(diff):.1f} "
            f"{'above' if diff >= 0 else 'below'} its average of {base_value:.1f}.")
    if up:
        text += f" Pushing it up: {listed(up)}."
    if down:
        text += f" Pulling it down: {listed(down)}."
    return text
