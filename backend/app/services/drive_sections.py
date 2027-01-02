"""Road sections of the mobile unit's drives, for the map. Never the raw track: it can show where people live."""

from pathlib import Path

import numpy as np
import pandas as pd

DRIVES = Path(__file__).resolve().parents[2] / "data" / "drives"


def days() -> list[str]:
    return sorted(p.name[:10] for p in DRIVES.glob("*_sections.csv"))


def sections_of(date: str) -> list[dict]:
    """``date`` goes into a file name: the caller checks that it is a real date."""
    path = DRIVES / f"{date}_sections.csv"
    if not path.exists():
        return []
    sections = pd.read_csv(path)
    # ml_engine.mobile.drive writes the error only together with values of a passed calibration
    calibrated = "error_ugm3" in sections and bool(sections["no2_ugm3"].notna().any())
    column, unit, error = ("no2_ugm3", "µg/m³", float(sections["error_ugm3"].iloc[0])) if calibrated else ("pct_vs_trip_adjusted", "% vs trip", None)  # after removing speed and drift
    shown = sections[["lat", "lon", column, "readings", "trips"]]
    shown = shown[np.isfinite(shown).all(axis=1)]
    return [{"lat": r["lat"], "lon": r["lon"], "value": round(r[column], 1), "unit": unit, "calibrated": calibrated,
             "error": error, "readings": int(r["readings"]), "trips": int(r["trips"])} for r in shown.to_dict("records")]


MIN_CELLS = 6  # fewer map cells along the road say nothing about a pattern


def cross_check(date: str) -> dict:
    """The drive against our map of that day: {"map": its value at each of ``sections_of``, "cells", "correlation", "by_chance", "difference", "text"}.
    Sections in one 250 m cell are averaged first, because the map has one value for them."""
    from app.services import map_picture, upload_data

    sections, out = sections_of(date), {"map": [], "cells": 0, "correlation": None, "by_chance": None, "difference": None}
    day = upload_data._run_day("no2_surface_fine.nc", date, *map_picture._fine_axes(date)) if sections and date in upload_data.available_dates() else None
    if day is None:
        return out | {"text": "No map of this day to compare with." if sections else ""}
    d = pd.DataFrame(sections)
    near = lambda axis, at: np.abs(day[axis].values[:, None] - at.to_numpy()).argmin(0)  # noqa: E731
    row, column = near("y", d["lat"]), near("x", d["lon"])
    d["map"] = day[next(iter(day.data_vars))].values[row, column]
    out["map"] = [None if np.isnan(v) else round(float(v), 1) for v in d["map"]]
    cells = d.dropna(subset="map").groupby([row[d["map"].notna()], column[d["map"].notna()]], sort=False)[["value", "map"]].mean()
    out["cells"] = len(cells)
    if d["calibrated"].all() and len(cells):
        out["difference"] = round(float((cells["value"] - cells["map"]).mean()), 1)
    if len(cells) < MIN_CELLS or cells.std().min() == 0:
        return out | {"text": f"Only {len(cells)} map cells along this road: too few to compare with the map."}
    sensor, ours = cells["value"].to_numpy(), cells["map"].to_numpy()
    shifted = [np.corrcoef(np.roll(sensor, k), ours)[0, 1] for k in range(len(cells))]  # neighbours are alike, so the pattern is moved along the road as a whole
    r, chance = float(shifted[0]), float(np.mean(np.array(shifted) >= shifted[0] - 1e-9))
    out |= {"correlation": round(r, 2), "by_chance": round(chance, 2)}
    text = f"Sensor against our map in {len(cells)} map cells: match {r:.2f} (1 is perfect). Moving the pattern along the road matches as well in {chance:.0%} of cases"
    text += ", so this can be chance." if chance > 0.05 else ", so it is probably not chance."
    if out["difference"] is not None:
        text += f" The sensor measured {abs(out['difference']):.0f} µg/m³ {'more' if out['difference'] > 0 else 'less'} than the map's daily average."
    return out | {"text": text + " One drive lasts about an hour; the map shows the whole day."}
