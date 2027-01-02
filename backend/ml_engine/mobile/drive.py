"""One evening of the mobile unit: clean the raw readings, check what moves the NO2 channel, typical signal by road section.

The unit is uncalibrated: every result is in volts or in % against the same trip. ``<date>_raw.csv`` is never changed.

    python -m ml_engine.mobile.drive 2027-01-01

Rules, fixed before the first run:
- warm-up: it explains the early rise if at least 75% of the rise came while still parked and 75% stayed after parking again;
  driving explains it if both are below 25%; anything else is not settled. The first 25 minutes are left out in every case.
- a stretch is "repeatedly higher" only if at least 3 sections in a row are above typical on every trip after removing speed
  and drift, and fewer than 5% of random shifts along the road do the same.
- speed matters if the 95% range of its effect leaves out zero with both ways of removing drift.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from ..forecasting.hindcast_data import MUMBAI_BBOX

DRIVES = Path(__file__).resolve().parents[2] / "data" / "drives"
CHANNELS = ("no2_v", "co_v", "nh3_v")
SUPPLY = 3.3  # volts
WARM_UP = 25  # minutes
STUCK = 60  # seconds
SION, METRES = (19.047, 72.8746), 111000  # the same reference point and scale as edge/drive-data/geo.py
EAST = METRES * np.cos(np.radians(SION[0]))
ROAD_START = -900  # metres east of SION; west of it is a parking place, which must never reach a result
SECTION = 200  # metres, as in the report
MIN_READINGS = 3
RUN, SHIFTS, CHANCE = 3, 10_000, 0.05


def _seconds(df: pd.DataFrame) -> pd.Series:
    t = pd.to_datetime(df["time"])
    return (t - t.iloc[0]).dt.total_seconds()


def _broken(v: pd.Series, seconds: pd.Series) -> pd.Series:
    same = seconds.groupby((v != v.shift()).cumsum())
    return (v <= 0) | (v >= SUPPLY) | (same.transform("max") - same.transform("min") >= STUCK)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """(rows worth using, removals). A row is counted under the first reason that applies; ``any_reason`` counts every rule on its own.
    Rows without a position stay, for work that needs none. A broken CO or NH3 value is blanked, since the NO2 of that row is still good.
    New columns: ``minute`` since the first row, ``peak`` = a short high value, marked and kept."""
    s = _seconds(df)
    west, south, east, north = MUMBAI_BBOX
    in_order = s > s.cummax().shift(fill_value=-1)
    ordered = s[in_order]
    # a break of 10 minutes may mean the unit was switched off, so the warm-up starts again
    warm = (ordered - ordered.groupby((ordered.diff() > 600).cumsum()).transform("min") < WARM_UP * 60).reindex(df.index, fill_value=False)
    broken = {c: _broken(df.loc[in_order, c], ordered).reindex(df.index, fill_value=False) for c in CHANNELS}
    rules = {
        "time_repeats_or_goes_back": ~in_order,
        "outside_mumbai": df["lat"].notna() & ~(df["lat"].between(south, north) & df["lon"].between(west, east)),
        "gps_worse_than_25_m_or_older_than_5_s": (df["gps_accuracy_m"] > 25) | (df["gps_age_s"] > 5),
        "no2_v_broken_or_missing": broken["no2_v"] | df["no2_v"].isna(),
        "warm_up_first_25_min": warm,
    }
    counts, gone = {"rows": len(df), "removed": {}, "any_reason": {k: int(m.sum()) for k, m in rules.items()}}, pd.Series(False, df.index)
    for reason, mask in rules.items():
        counts["removed"][reason] = int((mask & ~gone).sum())
        gone |= mask
    out = df[~gone].assign(minute=s[~gone] / 60)
    counts["any_reason"]["no_position"] = int(df["lat"].isna().sum())
    counts |= {"kept": len(out), "kept_without_position": int(out["lat"].isna().sum()), "kept_with_position": int(out["lat"].notna().sum())}
    for c in CHANNELS[1:]:
        counts[f"{c}_blanked"] = int(broken[c][out.index].sum())
        out[c] = out[c].mask(broken[c])
    above = out["no2_v"] - out["no2_v"].rolling(61, center=True, min_periods=1).median()  # 2 minutes
    out["peak"] = above > 5 * 1.4826 * (above - above.median()).abs().median()
    counts["peaks_marked"] = int(out["peak"].sum())
    return out, counts


def warm_up(df: pd.DataFrame) -> dict:
    """Did the early rise of the NO2 channel come from warming up or from driving? Uses the raw rows, which include the first minutes."""
    minute, v = _seconds(df) / 60, df["no2_v"]
    driving = minute[df["speed_kmh"].rolling(31, center=True, min_periods=1).median() > 5]  # 1 minute
    start = driving.min()
    level = lambda a, b: float(v[minute.between(a, b)].median())
    first, before, moving, road, after = level(0, 5), level(start - 5, start), level(start, start + 5), level(start + 5, start + 20), level(minute.max() - 5, minute.max())
    parked, stayed = (before - first) / (road - first), (after - first) / (road - first)
    verdict = "warm-up" if min(parked, stayed) >= 0.75 else "driving" if max(parked, stayed) < 0.25 else "not settled"
    still = minute < start
    return {"verdict": verdict, "driving_starts_min": start, "first_5_min_v": first, "last_5_min_before_driving_v": before,
            "first_5_min_driving_v": moving, "driving_min_5_to_20_v": road, "parked_again_last_5_min_v": after,
            "slope_while_parked_v_per_hour": 60 * float(np.polyfit(minute[still], v[still], 1)[0]),
            "share_of_rise_while_parked": parked, "share_of_rise_left_after_parking": stayed}


def on_road(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """(trip rows on the main road with ``s``, metres along it, the road line as x, y, s). The line is the median of all trips, as in the report."""
    x, y = (df["lon"] - SION[1]) * EAST, (df["lat"] - SION[0]) * METRES
    keep = (df["trip"] > 0) & (x > ROAD_START)
    d, x, y = df[keep].copy(), x[keep], y[keep]
    line = [(g, y[(x - g).abs() < 60].median()) for g in np.arange(ROAD_START, x.max() + 50, 50) if ((x - g).abs() < 60).any()]
    gx, gy = np.array(line).T
    gs = np.r_[0, np.cumsum(np.hypot(np.diff(gx), np.diff(gy)))]
    d["s"] = np.interp(x, gx, gs)
    return d, np.array([gx, gy, gs])


def _residual(y: np.ndarray, *columns: np.ndarray) -> np.ndarray:
    a = np.column_stack([np.ones(len(y)), *columns])
    return y - a @ np.linalg.lstsq(a, y, rcond=None)[0]


def relative(d: pd.DataFrame) -> pd.DataFrame:
    """Adds ``rel`` and ``adj``: the NO2 channel in % against the middle of the same trip, before and after removing speed and a straight drift.
    It uses the sensor resistance v / (supply - v) like the report: in a ratio the unknown pull-up value cancels out."""
    d = d.assign(log=np.log(d["no2_v"] / (SUPPLY - d["no2_v"])), rel=np.nan, adj=np.nan)
    for _, q in d.groupby("trip"):
        r = _residual(q["log"].to_numpy(), q["speed_kmh"], q["minute"])
        d.loc[q.index, "rel"] = 100 * np.expm1(q["log"] - q["log"].median())
        d.loc[q.index, "adj"] = 100 * np.expm1(r - np.median(r))
    return d


def by_section(d: pd.DataFrame, column: str, metres: int) -> pd.DataFrame:
    """Middle value per trip (row) and road section (column); empty with fewer than ``MIN_READINGS`` readings."""
    g = d.groupby(["trip", (d["s"] // metres).astype(int)])[column]
    return g.median().where(g.size() >= MIN_READINGS).unstack()


def speed_effect(d: pd.DataFrame, rng: np.random.Generator, block: int = 2, draws: int = 5000) -> dict:
    """Change of the NO2 channel per 10 km/h inside a trip, with a 95% range from drawing whole blocks of ``block`` minutes."""
    out = {}
    for drift, size in (("straight_line_per_trip", None), ("mean_of_every_5_min", 5)):
        for unit, y in (("volts", d["no2_v"]), ("percent", 100 * d["log"])):
            xy, xx = [], []
            for _, q in d.groupby("trip"):
                m = q["minute"] - q["minute"].min()
                part = pd.DataFrame({"x": q["speed_kmh"] / 10, "y": y[q.index]})
                part = part - part.groupby(m // size).transform("mean") if size else part.apply(lambda c: _residual(c.to_numpy(), m))
                xy += (part["x"] * part["y"]).groupby(m // block).sum().tolist()
                xx += (part["x"] ** 2).groupby(m // block).sum().tolist()
            xy, xx = np.array(xy), np.array(xx)
            pick = rng.integers(0, len(xx), (draws, len(xx)))
            low, high = np.percentile(xy[pick].sum(axis=1) / xx[pick].sum(axis=1), [2.5, 97.5])
            out.setdefault(drift, {})[unit] = {"per_10_kmh": xy.sum() / xx.sum(), "low": low, "high": high}
    return out | {"matters": all(np.sign(e["low"]) == np.sign(e["high"]) for v in out.values() for e in v.values()), "blocks": len(xx)}


def weather(d: pd.DataFrame) -> dict:
    """R2 of each gas channel on temperature, humidity and time. ``beyond_time``: what temperature and humidity add to time alone."""
    def r2(y, *names):
        return 1 - _residual(y, *(d.loc[y.index, n] for n in names)).var() / y.var(ddof=0)

    out = {"temp_time_correlation": d["temp_c"].corr(d["minute"]), "rh_time_correlation": d["rh_pct"].corr(d["minute"]),
           "temp_rh_correlation": d["temp_c"].corr(d["rh_pct"])}
    for c in CHANNELS:
        y = d[c].dropna()
        time = r2(y, "minute")
        out[c] = {"temp": r2(y, "temp_c"), "rh": r2(y, "rh_pct"), "both": r2(y, "temp_c", "rh_pct"), "time": time,
                  "beyond_time": r2(y, "temp_c", "rh_pct", "minute") - time}
    return out


def _longest_run(high: np.ndarray) -> np.ndarray:
    """Longest run of True along the last axis."""
    best = run = np.zeros(high.shape[:-1], int)
    for k in range(high.shape[-1]):
        run = (run + 1) * high[..., k]
        best = np.maximum(best, run)
    return best


def chance(high: np.ndarray, rng: np.random.Generator) -> dict:
    """``high``: [trip, section], above typical or not. How often do random shifts of each trip along the road give a shared run of ``RUN``?"""
    trips, n = high.shape
    at = (np.arange(n) + rng.integers(0, n, (SHIFTS, trips, 1))) % n
    runs = _longest_run(high[np.arange(trips)[:, None], at].all(axis=1))
    return {"share_of_shifts_with_run": float((runs >= RUN).mean()), "observed_longest_run": int(_longest_run(high.all(axis=0))),
            "run_possible": bool(_longest_run(high).min() >= RUN),  # a trip without such a run of its own makes the share 0 by itself
            "sections": n, "distinct_shifts": n**trips, "distinct_relative_shifts": n ** (trips - 1)}


def analyse(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """(the 100 m sections, every check)"""
    rng = np.random.default_rng(0)
    df, counts = clean(raw)
    d, (gx, gy, gs) = on_road(df)
    d = relative(d)

    agreement, shifts = {}, {}
    for name, column in (("before", "rel"), ("after", "adj")):
        table = by_section(d, column, SECTION)
        agreement[name] = {f"{a}-{b}": table.loc[a].corr(table.loc[b]) for a, b in combinations(table.index, 2)}
        table = table.dropna(axis=1)
        shifts[name] = chance(table.to_numpy() > 0, rng)
        shifts[name]["sections_higher_on_all_trips_start_m"] = [int(k) * SECTION for k in table.columns[(table > 0).all()]]
    after = shifts["after"]
    shifts["repeatedly_higher"] = after["observed_longest_run"] >= RUN and after["share_of_shifts_with_run"] < CHANCE

    rel, adj = by_section(d, "rel", 100), by_section(d, "adj", 100)
    middle = np.minimum(rel.columns * 100 + 50, gs[-1])
    sections = pd.DataFrame({
        "lat": (SION[0] + np.interp(middle, gs, gy) / METRES).round(6), "lon": (SION[1] + np.interp(middle, gs, gx) / EAST).round(6),
        "pct_vs_trip": rel.median().round(2), "pct_vs_trip_adjusted": adj.median().round(2),
        "readings": (d["s"] // 100).astype(int).value_counts(), "trips": rel.notna().sum()})
    checks = {"removals": counts, "warm_up": warm_up(raw), "road_readings": len(d), "speed": speed_effect(d, rng),
              "temperature_humidity_r2": weather(df), "trip_agreement": agreement, "chance": shifts}
    return sections[sections["trips"] > 0], checks


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return round(float(value), 4) if isinstance(value, float) else value.item() if isinstance(value, np.generic) else value


def main(day: str) -> None:
    day = date.fromisoformat(day).isoformat()
    sections, checks = analyse(pd.read_csv(DRIVES / f"{day}_raw.csv"))
    checks = _plain(checks)
    sections.to_csv(DRIVES / f"{day}_sections.csv", index=False)
    (DRIVES / f"{day}_checks.json").write_text(json.dumps(checks, indent=2, allow_nan=False))

    c, w, sp, th, ag, ch = (checks[k] for k in ("removals", "warm_up", "speed", "temperature_humidity_r2", "trip_agreement", "chance"))
    print(f"Mobile unit {day}, uncalibrated (volts, or % against the same trip)\n\nRows {c['rows']}, kept {c['kept']}, with a position {c['kept_with_position']}, on the main road {checks['road_readings']}")
    for reason, n in c["removed"].items():
        print(f"  {reason:40} {n:5}  (rule alone {c['any_reason'][reason]})")
    print(f"  kept but without a position {c['kept_without_position']}, CO blanked {c['co_v_blanked']}, NH3 blanked {c['nh3_v_blanked']}, short peaks marked {c['peaks_marked']}")
    print(f"\nEarly rise: {w['verdict']}. First {w['first_5_min_v']:.3f} V, before driving {w['last_5_min_before_driving_v']:.3f}, driving {w['driving_min_5_to_20_v']:.3f}, "
          f"parked again {w['parked_again_last_5_min_v']:.3f}: {w['share_of_rise_while_parked']:.0%} came while parked, {w['share_of_rise_left_after_parking']:.0%} stayed")
    print("\n1 Speed, per 10 km/h:", "matters" if sp["matters"] else "not shown")
    for drift in ("straight_line_per_trip", "mean_of_every_5_min"):
        v, p = sp[drift]["volts"], sp[drift]["percent"]
        print(f"  {drift:24} {v['per_10_kmh']:+.4f} V ({v['low']:+.4f} to {v['high']:+.4f}), resistance {p['per_10_kmh']:+.2f}% ({p['low']:+.2f} to {p['high']:+.2f})")
    print("2 Temperature and humidity, R2")
    for name in CHANNELS:
        print(f"  {name:6}", ", ".join(f"{k} {v:.2f}" for k, v in th[name].items()))
    print(f"  temperature against time r = {th['temp_time_correlation']:.2f}, humidity against time r = {th['rh_time_correlation']:.2f}")
    print("3 Trip agreement of 200 m sections")
    for name in ("before", "after"):
        print(f"  {name:6}", ", ".join(f"trips {k} r = {v:.2f}" for k, v in ag[name].items()))
    print("4 Chance of 3 sections in a row above typical on every trip")
    for name in ("before", "after"):
        q = ch[name]
        print(f"  {name:6} {q['share_of_shifts_with_run']:.1%} of shifts; observed longest run {q['observed_longest_run']}, sections from {q['sections_higher_on_all_trips_start_m']} m; only {q['distinct_relative_shifts']} different relative shifts"
              + ("" if q["run_possible"] else "; 0% by construction, one trip has no such run of its own"))
    print("  Repeatedly higher stretch:", "yes" if ch["repeatedly_higher"] else "no")


if __name__ == "__main__":
    main(sys.argv[1])
