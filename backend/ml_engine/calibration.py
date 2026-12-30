"""City calibration of the ground-level NO2 map to CPCB stations.

The national surface model is trained on 115 cities and can be off by a constant factor in one of them. The
correction is a single multiplier per city: the median over stations of (CPCB mean / map mean). It keeps the
map's pattern, and one vote per station keeps a few odd sensors from deciding it. Refit with:

    uv run python -m ml_engine.calibration --city mumbai

which needs stored runs (outputs/runs) and hourly station files (cache/hindcast/<city>/openaq).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .config import PRETRAINED_SURFACE_MODEL
from .grid import GridSpec

CALIBRATION_FILE = PRETRAINED_SURFACE_MODEL.with_name("cpcb_calibration.json")
MIN_HOURS = 16  # valid hours for a daily mean (CPCB's 24-hour rule)
MIN_CITY_CORRELATION = 0.3  # a sensor that does not follow the city's daily changes is treated as faulty


def calibration_for(bbox) -> dict | None:
    """The calibration of the city whose area contains the centre of ``bbox``, or None."""
    lon, lat = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    for city, c in (json.loads(CALIBRATION_FILE.read_text()) if CALIBRATION_FILE.exists() else {}).items():
        w, s, e, n = c["bbox"]
        if w <= lon <= e and s <= lat <= n:
            return {"city": city, **c}
    return None


def station_days(city_dir: Path) -> pd.DataFrame:
    """Daily CPCB means of the sensors that follow the city's day-to-day changes (judged without the map)."""
    sensors = pd.read_csv(city_dir / "live_sensors.csv").drop_duplicates("sensor_id").set_index("sensor_id")
    files, days = {}, {}
    for path in sorted((city_dir / "openaq").glob("sensor_*.csv.gz")):
        files.setdefault(int(path.name.split("_")[1]), []).append(path)
    for sid, paths in files.items():
        hours = pd.concat([pd.read_csv(p) for p in paths]).drop_duplicates("date")
        hours = hours[(hours["no2"] > 0) & (hours["no2"] <= 500)]
        daily = hours.groupby(hours["date"].str[:10])["no2"].agg(["mean", "count"])
        if sid in sensors.index:
            days[sid] = daily.loc[daily["count"] >= MIN_HOURS, "mean"]
    wide = pd.DataFrame(days)
    ok = wide.columns[wide.corrwith(wide.median(axis=1)) >= MIN_CITY_CORRELATION]
    long = wide[ok].rename_axis("date").reset_index().melt("date", var_name="station_id", value_name="no2").dropna()
    return long.join(sensors[["lat", "lon"]], on="station_id")


def pair_with_maps(stations: pd.DataFrame, runs_root: Path) -> pd.DataFrame:
    """Station-days with the uncalibrated map value at the station (one run per station-day, ensemble runs first)."""
    reports = [(p.parent, json.loads(p.read_text())) for p in sorted(runs_root.glob("*/report.json"))]
    out = []
    for run_dir, r in sorted(reports, key=lambda x: "ensemble_downscaler" not in x[1]):
        info = r.get("pretrained_surface_model")
        if not info:
            continue
        with xr.open_dataset(run_dir / "no2_surface_fine.nc", engine="h5netcdf") as ds:
            surface = ds["no2_surface"].load()
        rows, cols, inside = GridSpec(**r["grids"]["fine"]).index_of(stations["lon"].values, stations["lat"].values)
        t = pd.Series(range(surface.sizes["time"]), index=pd.DatetimeIndex(surface.time.values).strftime("%Y-%m-%d"))
        t_idx = t.reindex(stations["date"]).values
        keep = inside & np.isfinite(t_idx)
        raw = surface.values[t_idx[keep].astype(int), rows[keep], cols[keep]] / info.get("calibration", {}).get("factor", 1.0)
        out.append(stations[keep].assign(map=raw))
    return pd.concat(out).drop_duplicates(["station_id", "date"]).reset_index(drop=True)


def fit_factor(pairs: pd.DataFrame) -> float:
    means = pairs.groupby("station_id")[["no2", "map"]].mean()
    return float((means["no2"] / means["map"]).median())


def evaluate(pairs: pd.DataFrame, n_groups: int = 5) -> dict:
    """Score on stations *and* periods left out of the fit. A period ends where the maps have a gap of over 30 days."""
    dates = pd.to_datetime(pairs["date"])
    unique = pd.Series(np.sort(dates.unique()))
    period = dates.map(dict(zip(unique, (unique.diff().dt.days > 30).cumsum())))
    ids = np.random.default_rng(0).permutation(np.sort(pairs["station_id"].unique()))
    group = pairs["station_id"].map({s: i % n_groups for i, s in enumerate(ids)})
    pred = np.full(len(pairs), np.nan)
    for p in period.unique():
        for g in range(n_groups):
            test, train = (period == p) & (group == g), (period != p) & (group != g)
            pred[test] = pairs.loc[test, "map"] * fit_factor(pairs[train])
    score = lambda v: {"rmse": round(float(np.sqrt(np.mean((v - pairs["no2"]) ** 2))), 1),  # noqa: E731
                       "bias": round(float(np.mean(v - pairs["no2"])), 1)}
    return {"design": f"left-out stations in left-out periods ({period.nunique()} periods)",
            "n": len(pairs), "before": score(pairs["map"]), "after": score(pred)}


def main() -> None:
    from .forecasting.hindcast_data import CITY_BBOX

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--city", required=True, choices=sorted(CITY_BBOX))
    p.add_argument("--runs", default="outputs/runs")
    args = p.parse_args()
    city = args.city
    pairs = pair_with_maps(station_days(Path("cache/hindcast") / city), Path(args.runs))
    result = {"bbox": list(CITY_BBOX[city]), "factor": round(fit_factor(pairs), 3),
              "stations": int(pairs["station_id"].nunique()), "days": int(pairs["date"].nunique()),
              "first_day": pairs["date"].min(), "last_day": pairs["date"].max(), "validation": evaluate(pairs)}
    known = json.loads(CALIBRATION_FILE.read_text()) if CALIBRATION_FILE.exists() else {}
    CALIBRATION_FILE.write_text(json.dumps({**known, city: result}, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
