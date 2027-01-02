"""How the ground-level NO2 map compares with the CPCB stations: every station day, and the scores from them.

``python -m ml_engine.report.accuracy`` rewrites the stored pairs from the model runs of the bundled maps.
"""

from __future__ import annotations

import functools

import pandas as pd

from .station_check import DAILY_CSVS, STATIONS_CSV, readings

PAIRS_CSV = STATIONS_CSV.with_name("map_vs_cpcb_mumbai.csv")
LIMIT = 80.0  # CPCB 24-hour limit for NO2, ug/m3
MIN_DAYS = 10  # fewer days of a station say little about how often it exceeds


@functools.lru_cache(maxsize=1)
def pairs() -> pd.DataFrame:
    return pd.read_csv(PAIRS_CSV)


def scores() -> list[dict]:
    """One row per period; ``error_of_average`` is what always answering the average would give."""
    rows = []
    for period, d in pairs().groupby("period"):
        over = d[d["cpcb_ugm3"] > LIMIT]
        by = {k: d.groupby(k)[["map_ugm3", "cpcb_ugm3"]].mean().corr().iloc[0, 1] for k in ("date", "sensor_id")}
        rows.append({"period": period, "stations": int(d["sensor_id"].nunique()), "station_days": len(d),
                     "mean_error": round(float(d["error_ugm3"].abs().mean()), 1),
                     "rmse": round(float((d["error_ugm3"] ** 2).mean() ** 0.5), 1),
                     "error_of_average": round(float(d["cpcb_ugm3"].std()), 1),
                     "match_days": round(float(by["date"]), 2), "match_places": round(float(by["sensor_id"]), 2),
                     "above_limit": len(over), "above_limit_found": int((over["map_ugm3"] > LIMIT).sum()),
                     "above_limit_cpcb": round(float(over["cpcb_ugm3"].mean())), "above_limit_map": round(float(over["map_ugm3"].mean()))})
    return rows


def as_text() -> str:
    return "\n".join(
        f"- **{s['period']}** ({s['stations']} CPCB stations, {s['station_days']} station days): off by {s['mean_error']} µg/m³ on "
        f"average (RMSE {s['rmse']}; always answering the average would give {s['error_of_average']}). Match with good and bad days {s['match_days']}, with cleaner and dirtier places {s['match_places']} (1 is perfect). "
        f"It found {s['above_limit_found']} of {s['above_limit']} readings above the CPCB limit." for s in scores())


def years() -> dict:
    """Station and map averages of both years on the same days (1 Nov-20 Dec) and stations."""
    d = pairs()[lambda p: p["date"].str[5:] <= "12-20"]
    d = d[d.groupby(["sensor_id", d["date"].str[5:]])["period"].transform("nunique") == 2]
    mean = d.groupby(["period", "sensor_id"])[["cpcb_ugm3", "map_ugm3"]].mean().groupby("period").mean()
    (before, map_before), (after, map_after) = mean.to_numpy()
    return {"years_n": d["sensor_id"].nunique(), "years_before": before, "years_after": after,
            "years_map_before": map_before, "years_map_after": map_after}


def record() -> pd.DataFrame:
    """Measured days above the limit of every station with ``MIN_DAYS`` in each period."""
    g = pairs().assign(over=lambda d: d["cpcb_ugm3"] > LIMIT).groupby(["period", "station"])
    t = g.agg(lat=("lat", "first"), lon=("lon", "first"), days_above=("over", "sum"), days=("over", "size"),
              highest=("cpcb_ugm3", "max")).reset_index()
    return t[t["days"] >= MIN_DAYS]


def priorities() -> list[dict]:
    """Stations by number of days above the limit in each period, most often first."""
    t = record()
    t = t[t["days_above"] > 0]
    return t.sort_values(["period", "days_above"], ascending=False).to_dict("records")


def priorities_text(most: int = 5) -> str:
    lines = []
    for period, rows in pd.DataFrame(priorities()).groupby("period", sort=False):
        lines.append(f"**{period}**")
        lines += [f"{i}. {r.station}: {r.days_above} of {r.days} days, highest {r.highest:.0f} µg/m³"
                  for i, r in enumerate(rows.head(most).itertuples(), 1)]
    return "\n".join(lines)


def main() -> None:
    import xarray as xr

    from app.services import upload_data

    from ..service import _files_run_dir

    stations, out = pd.read_csv(STATIONS_CSV).drop_duplicates("sensor_id"), []
    for path in DAILY_CSVS:
        d = readings(path).merge(stations, on="sensor_id", suffixes=("", "_all"))
        run = _files_run_dir(upload_data.period_dir(d["date"].iloc[0]))
        with xr.open_dataset(run / "no2_surface_fine.nc", engine="h5netcdf") as ds:
            a = ds[next(iter(ds.data_vars))]
            d = d[d["lon"].between(float(a.x.min()), float(a.x.max())) & d["lat"].between(float(a.y.min()), float(a.y.max()))]
            d["map_ugm3"] = a.sel(time=xr.DataArray(pd.to_datetime(d["date"]), dims="p"), x=xr.DataArray(d["lon"], dims="p"),
                                  y=xr.DataArray(d["lat"], dims="p"), method="nearest").values.round(1)
        out.append(d.assign(period=f"Nov-Dec {path.stem[-4:]}", station=d["name"], cpcb_ugm3=d["no2"], model_run=run.name,
                            error_ugm3=(d["map_ugm3"] - d["no2"]).round(1), cpcb_source="CPCB/state board station via OpenAQ, daily mean",
                            map_source="Sentinel-5P OFFL L3 NO2 + ERA5-Land, AirQ Insight ground-level model"))
    columns = ["period", "date", "sensor_id", "station", "lat", "lon", "cpcb_ugm3", "map_ugm3", "error_ugm3", "cpcb_source", "map_source", "model_run"]
    pd.concat(out)[columns].dropna(subset=["map_ugm3"]).sort_values(["date", "sensor_id"]).to_csv(PAIRS_CSV, index=False)


if __name__ == "__main__":
    main()


def score_of(date: str) -> dict:
    """The score of the period a day belongs to; of the newest period for a day after it."""
    rows = scores()
    return next((s for s in rows if s["period"].endswith(date[:4])), max(rows, key=lambda s: s["period"][-4:]))
