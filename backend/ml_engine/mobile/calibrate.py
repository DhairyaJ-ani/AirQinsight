"""Does the mobile unit measure NO2? Its volts against a CPCB station it stood beside for 5 to 7 days.

START leaves out the warm-up (Indian time), END is the last whole day:

    python -m ml_engine.mobile.calibrate 12238591 2027-01-03T20:00 2027-01-09

``calibration.json`` is written only when all three parts of the pass rule hold on days the fit has not seen.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime

import numpy as np
import pandas as pd

from ..report.station_check import MIN_HOURS, STATIONS_CSV, STUCK_DAYS, UNUSED_CSV
from .drive import DRIVES, WARM_UP, _broken, read_raw

CALIBRATION = DRIVES / "calibration.json"
INPUTS = ["no2_v", "temp_c", "rh_pct"]
HIGHEST = 500  # ug/m3; more is a broken sensor, as in app/services/latest_days.py
MIN_MINUTES = 45  # minutes with a reading that make an hour
FIRST_CHECK_DAYS = 3  # up to this many days are a first check, never a calibration

# The pass rule, fixed on 2 January 2027 before any measurement beside a station. Do not change it after seeing a result.
MIN_HIDDEN_DAYS, MIN_HIDDEN_HOURS = 2, 30
MIN_GAIN = 0.20  # RMSE below that of always guessing the average of the fitting days
MIN_CORRELATION = 0.6


def unit_hours(d: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Hourly averages from ``start`` to the end of the day ``end``, by the start of the hour in Indian time."""
    when = pd.to_datetime(d["time"], format="ISO8601", utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d = d[INPUTS].set_index(when).sort_index()
    d = d[~d.index.duplicated()]
    on = d.index.to_series()  # a restart during the run warms up again, as in ``drive.clean``
    d = d[on - on.groupby((on.diff() > pd.Timedelta(minutes=10)).cumsum()).transform("min") >= pd.Timedelta(minutes=WARM_UP)].dropna()
    d = d[~_broken(d["no2_v"], pd.Series((d.index - d.index[0]).total_seconds(), d.index))] if len(d) else d  # a stuck or impossible voltage
    d = d[(d.index >= pd.Timestamp(start)) & (d.index < pd.Timestamp(end) + pd.Timedelta(days=1))]
    minutes = d.index.floor("min").to_series().groupby(d.index.floor("h")).nunique()
    return d.groupby(d.index.floor("h")).mean()[minutes >= MIN_MINUTES].rename_axis("hour")


def clean_station(h: pd.DataFrame) -> pd.Series:
    """Station NO2 by hour, cleaned as in ``app.services.latest_days.update_stations``."""
    h = h[(h["no2"] > 0) & (h["no2"] <= HIGHEST)].drop_duplicates("date").sort_values("date")
    h = h[h.groupby((h["no2"] != h["no2"].shift()).cumsum())["no2"].transform("size") < STUCK_DAYS]
    return h.set_index(pd.to_datetime(h["date"]))["no2"]


def station_hours(sensor_id: int, start: str, end: str) -> pd.Series:
    from ..ingestion.openaq import OpenAQClient, _fetch_hours_range

    before = str((pd.Timestamp(start) - pd.Timedelta(days=1)).date())  # the request is in UTC, the day is Indian
    return clean_station(_fetch_hours_range(OpenAQClient(), sensor_id, before, end))


def _fit(d: pd.DataFrame, inputs: list[str]) -> np.ndarray:
    return np.linalg.lstsq(np.column_stack([np.ones(len(d)), d[inputs]]), d["no2"], rcond=None)[0]


def _apply(k: np.ndarray, d: pd.DataFrame, inputs: list[str]) -> np.ndarray:
    return k[0] + d[inputs].to_numpy() @ k[1:]


def _rmse(guess, truth) -> float:
    return float(np.sqrt(np.mean((guess - truth) ** 2)))


def check(shared: pd.DataFrame) -> dict:
    """``shared``: no2_v, temp_c, rh_pct and the station's no2 by hour. "result" is "passed", "failed", "first check" or "not enough data"."""
    shared = shared.sort_index()
    day = shared.index.normalize()
    size = shared.groupby(day).size()
    full = size.index[size >= MIN_HOURS]  # an evening is not a day
    out = {"result": "not enough data", "days": len(full), "hours": len(shared)}
    if len(full) < 2:
        return out
    cut = full[-MIN_HIDDEN_DAYS] if len(full) > MIN_HIDDEN_DAYS else full[1]  # the first day always stays for the fit
    fit, hidden = shared[day < cut], shared[day >= cut]
    k, truth = _fit(fit, INPUTS), hidden["no2"].to_numpy()
    guess = _apply(k, hidden, INPUTS)
    rmse, rmse_mean = _rmse(guess, truth), _rmse(fit["no2"].mean(), truth)
    rmse_without = _rmse(_apply(_fit(fit, INPUTS[1:]), hidden, INPUTS[1:]), truth)
    correlation = float(np.corrcoef(guess, truth)[0, 1]) if np.ptp(guess) > 0 and np.ptp(truth) > 0 else 0.0
    rules = {"better than the average": rmse <= (1 - MIN_GAIN) * rmse_mean, "better than without no2_v": rmse < rmse_without,
             "follows the station": correlation >= MIN_CORRELATION}
    enough = (full >= cut).sum() >= MIN_HIDDEN_DAYS and len(hidden) >= MIN_HIDDEN_HOURS
    out |= {**dict(zip("abcd", map(float, k))), "rmse": rmse, "rmse_mean": rmse_mean, "rmse_without": rmse_without, "correlation": correlation,
            "ranges": {c: [float(fit[c].min()), float(fit[c].max())] for c in [*INPUTS, "no2"]}, "rules": rules,
            "fit_days": [str(fit.index[0].date()), str(fit.index[-1].date())], "fit_hours": len(fit),
            "hidden_days": [str(hidden.index[0].date()), str(hidden.index[-1].date())], "hidden_hours": len(hidden)}
    out["hidden_outside"] = int(predict(out, hidden).isna().sum())
    if len(full) <= FIRST_CHECK_DAYS:
        out["result"] = "first check"
    elif enough:
        out["result"] = "passed" if all(rules.values()) else "failed"
    return out


def predict(cal: dict, d: pd.DataFrame) -> pd.Series:
    """NO2 in ug/m3; NaN where an input or the result is outside what the fit has seen."""
    no2 = cal["a"] + cal["b"] * d["no2_v"] + cal["c"] * d["temp_c"] + cal["d"] * d["rh_pct"]
    inside = no2.between(*cal["ranges"]["no2"])
    for c in INPUTS:
        inside &= d[c].between(*cal["ranges"][c])
    return no2.where(inside)


def save(r: dict, station: str, sensor_id: int) -> bool:
    """Writes ``CALIBRATION`` if ``r`` passed."""
    if r["result"] != "passed":
        return False
    keys = ["a", "b", "c", "d", "ranges", "rmse", "correlation", "hours", "fit_days", "fit_hours", "hidden_days", "hidden_hours"]
    cal = {"passed": True, "formula": "no2 = a + b*no2_v + c*temp_c + d*rh_pct", "station": station, "sensor_id": sensor_id, **{k: r[k] for k in keys}}
    CALIBRATION.write_text(json.dumps(cal, indent=1))
    return True


def load() -> dict | None:
    """The passed calibration; None if there is none or the file is broken."""
    try:
        cal = json.loads(CALIBRATION.read_text())
        numbers = [cal[k] for k in ("a", "b", "c", "d", "rmse")] + [v for c in [*INPUTS, "no2"] for v in (cal["ranges"][c][0], cal["ranges"][c][1])]
        return cal if cal["passed"] is True and all(map(math.isfinite, numbers)) else None
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def report(r: dict) -> str:
    lines = [f"{r['hours']} shared hours, {r['days']} days with at least {MIN_HOURS} of them"]
    if "rmse" in r:
        ok = {name: "yes" if held else "NO" for name, held in r["rules"].items()}
        lines += [f"fit:    {r['fit_days'][0]} to {r['fit_days'][1]}, {r['fit_hours']} hours",
                  f"hidden: {r['hidden_days'][0]} to {r['hidden_days'][1]}, {r['hidden_hours']} hours (needs {MIN_HIDDEN_DAYS} days and {MIN_HIDDEN_HOURS} hours), "
                  f"{r['hidden_outside']} of them outside the range of the fit",
                  f"no2 = {r['a']:.4g} + {r['b']:.4g}*no2_v + {r['c']:.4g}*temp_c + {r['d']:.4g}*rh_pct",
                  "seen in the fit: " + ", ".join(f"{c} {lo:.4g} to {hi:.4g}" for c, (lo, hi) in r["ranges"].items()),
                  f"error on the hidden days (RMSE): {r['rmse']:.1f} ug/m3",
                  f"  always guessing the average:   {r['rmse_mean']:.1f}   at least {MIN_GAIN:.0%} lower? {ok['better than the average']}",
                  f"  same formula without no2_v:    {r['rmse_without']:.1f}   lower? {ok['better than without no2_v']}",
                  f"correlation with the station:    {r['correlation']:.2f}   at least {MIN_CORRELATION}? {ok['follows the station']}"]
    meaning = {"passed": "the unit may show ug/m3 inside the range above", "failed": "do not convert volts to ug/m3",
               "first check": f"{FIRST_CHECK_DAYS} days or fewer are not a calibration; do not convert volts to ug/m3",
               "not enough data": "measure longer; do not convert volts to ug/m3"}
    return "\n".join([*lines, f"RESULT: {r['result']} - {meaning[r['result']]}"])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Compare the mobile unit with the CPCB station it stood beside")
    p.add_argument("sensor_id", type=int, help="OpenAQ NO2 sensor, from ml_engine/pretrained/cpcb_no2_stations.csv")
    p.add_argument("start", help="YYYY-MM-DDTHH:MM, Indian time, after the warm-up")
    p.add_argument("end", help="YYYY-MM-DD, last day")
    args = p.parse_args(argv)
    try:
        start, end = datetime.strptime(args.start, "%Y-%m-%dT%H:%M"), datetime.strptime(args.end, "%Y-%m-%d")
    except ValueError:
        p.error("START must look like 2027-01-03T20:00 and END like 2027-01-09")
    if start.date() > end.date():
        p.error("START is after END")
    unused = pd.read_csv(UNUSED_CSV).set_index("sensor_id")
    if args.sensor_id in unused.index:
        name, why = unused.loc[args.sensor_id, ["name", "why"]]
        p.error(f"{name} cannot be used: " + ("its NO2 sensor looks stuck on one value" if why == "stuck" else "its NO2 does not follow the other stations"))
    known = pd.read_csv(STATIONS_CSV).set_index("sensor_id")
    if args.sensor_id not in known.index:
        p.error(f"{args.sensor_id} is not in {STATIONS_CSV.name}")
    station = known.loc[args.sensor_id]
    files = sorted(DRIVES.glob("*_raw.csv"))
    if not files:
        p.error(f"no *_raw.csv in {DRIVES}")
    raw = pd.concat(map(read_raw, files))
    unit = unit_hours(raw, args.start, args.end)
    print(f"{station['name']} ({args.sensor_id}), {args.start} to {args.end}")
    print(f"unit: {len(unit)} hours with at least {MIN_MINUTES} minutes of data")
    if len(unit):
        cpcb = station_hours(args.sensor_id, args.start, args.end)
        print(f"station: {cpcb.index.isin(unit.index).sum()} valid readings in these hours")
        r = check(unit.join(cpcb, how="inner"))
    else:
        r = {"result": "not enough data", "days": 0, "hours": 0}
    print(report(r))
    if save(r, station["name"], args.sensor_id):
        print(f"Saved {CALIBRATION}")
    elif r["result"] == "failed" and CALIBRATION.exists():
        withdrawn = CALIBRATION.with_name("calibration_withdrawn.json")
        CALIBRATION.replace(withdrawn)  # the newest comparison decides: a unit that failed must not show ug/m3
        print(f"The older calibration is no longer used. It was renamed to {withdrawn.name}.")
    elif CALIBRATION.exists():
        print(f"Nothing written. An older {CALIBRATION} is still there and was not changed.")
    else:
        print("Nothing written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
