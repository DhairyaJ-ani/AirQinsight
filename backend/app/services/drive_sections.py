"""Road sections of the mobile unit's drives, for the map. Never the raw track: it can show where people live."""

from pathlib import Path

import numpy as np
import pandas as pd

from ml_engine.mobile import calibrate

DRIVES = Path(__file__).resolve().parents[2] / "data" / "drives"


def sections_of(date: str) -> list[dict]:
    """``date`` goes into a file name: the caller checks that it is a real date."""
    path = DRIVES / f"{date}_sections.csv"
    if not path.exists():
        return []
    sections = pd.read_csv(path)
    calibration = calibrate.load() if "no2_ugm3" in sections else None
    column, unit, error = ("no2_ugm3", "µg/m³", round(calibration["rmse"], 1)) if calibration else ("pct_vs_trip", "% vs trip", None)
    shown = sections[["lat", "lon", column, "readings", "trips"]]
    shown = shown[np.isfinite(shown).all(axis=1)]
    return [{"lat": r["lat"], "lon": r["lon"], "value": round(r[column], 1), "unit": unit, "calibrated": bool(calibration),
             "error": error, "readings": int(r["readings"]), "trips": int(r["trips"])} for r in shown.to_dict("records")]
