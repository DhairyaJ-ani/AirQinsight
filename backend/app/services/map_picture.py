"""Picture of a stored day's ground-level NO2 with the CPCB readings on top: for the chat and the case file."""

from __future__ import annotations

import functools
import io

import numpy as np
import xarray as xr

from app.services import upload_data
from ml_engine.report import accuracy, station_check
from ml_engine.service import _files_run_dir

MAP_TOP = 100  # ug/m3 at the end of the colour scale; the limit is 80
AROUND_DEG = 0.06  # shown on each side of a neighbourhood


@functools.lru_cache(maxsize=32)
def map_png(date: str, lat: float | None, lon: float | None) -> bytes | None:
    from matplotlib.figure import Figure

    day = upload_data._run_day("no2_surface_fine.nc", date, *_fine_axes(date)) if date in upload_data.available_dates() else None
    if day is None:
        return None
    values = day[next(iter(day.data_vars))]
    x, y = values.x.values, values.y.values
    fig = Figure(figsize=(6.4, 7.2), dpi=110, layout="constrained")
    ax = fig.subplots()
    colours = {"cmap": "turbo", "vmin": 0, "vmax": MAP_TOP}
    image = ax.pcolormesh(x, y, values.values, shading="nearest", **colours)
    s = station_check.stations()
    s = s.assign(value=[station_check.stored_day_mean(int(i), date) for i in s["sensor_id"]]).dropna(subset="value")
    ax.scatter(s["lon"], s["lat"], c=s["value"].astype(float), s=90, edgecolors="white", linewidths=1.5, **colours)
    for r in s.itertuples():
        ax.annotate(f"{r.value:.0f}", (r.lon, r.lat), xytext=(7, 5), textcoords="offset points", fontsize=8, color="white",
                    fontweight="bold" if r.value > accuracy.LIMIT else "normal", clip_on=True,
                    bbox={"boxstyle": "round,pad=0.15", "fc": "#b91c1c" if r.value > accuracy.LIMIT else "#000000aa", "ec": "none"})
    if lat is not None and lon is not None:
        ax.set_xlim(max(x.min(), lon - AROUND_DEG), min(x.max(), lon + AROUND_DEG))
        ax.set_ylim(max(y.min(), lat - AROUND_DEG), min(y.max(), lat + AROUND_DEG))
    else:
        ax.set_xlim(x.min(), x.max())
        ax.set_ylim(y.min(), y.max())
    ax.set_aspect(1 / np.cos(np.radians(y.mean())))
    ax.set_title(f"Ground-level NO₂, {date}\nColours: our model's estimate. Circles: measured at CPCB stations.", fontsize=9)
    ax.set_xlabel("Longitude", fontsize=8)
    ax.set_ylabel("Latitude", fontsize=8)
    ax.tick_params(labelsize=7)
    bar = fig.colorbar(image, ax=ax, shrink=0.7, extend="max")
    bar.ax.axhline(accuracy.LIMIT, color="black", linewidth=2)
    bar.set_label("µg/m³, daily mean (black line: CPCB limit, 80)", fontsize=8)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    return buffer.getvalue()


def _fine_axes(date: str) -> tuple[np.ndarray, np.ndarray]:
    path = _files_run_dir(upload_data.period_dir(date)) / "no2_surface_fine.nc"
    if not path.exists():
        return np.array([0.0]), np.array([0.0])
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        return ds.y.values, ds.x.values
