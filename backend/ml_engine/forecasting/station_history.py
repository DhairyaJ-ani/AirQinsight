"""Hourly CPCB history of a city's live NO2 stations: the training data of station_trees.py and station_convlstm.py.

    python -m ml_engine.forecasting.station_history --city mumbai --start 2025-01-01

Writes ``cache/hindcast/<city>/live_sensors.csv`` (sensors that still report) and one file per sensor and quarter
under ``openaq/``, which is what ``station_convlstm.load_history`` reads. Finished quarters are never downloaded
twice, so a stopped download resumes and a later run only adds the new hours.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .hindcast_data import CITY_BBOX

log = logging.getLogger(__name__)

CACHE = Path("cache/hindcast")
LIVE_WITHIN_DAYS = 14  # a sensor silent for longer than this is not live


def live_sensors(client, bbox, now: pd.Timestamp) -> pd.DataFrame:
    """NO2 sensors (µg/m³) inside ``bbox`` whose location reported in the last LIVE_WITHIN_DAYS days."""
    from ..ingestion.openaq import NO2_UGM3_PARAMETER

    found = client.get("/locations", {"bbox": ",".join(map(str, bbox)), "parameters_id": NO2_UGM3_PARAMETER, "limit": 1000})
    rows = []
    for loc in found["results"]:
        last = pd.Timestamp(((loc.get("datetimeLast") or {}).get("utc") or "1970-01-01")[:10])
        if last < now.normalize() - pd.Timedelta(days=LIVE_WITHIN_DAYS):
            continue
        rows += [{"sensor_id": s["id"], "location_id": loc["id"], "name": loc["name"],
                  "lat": loc["coordinates"]["latitude"], "lon": loc["coordinates"]["longitude"]}
                 for s in loc["sensors"] if s["parameter"]["id"] == NO2_UGM3_PARAMETER]
    return pd.DataFrame(rows, columns=["sensor_id", "location_id", "name", "lat", "lon"])


def quarters(start: str, end: str) -> list[tuple[str, str]]:
    """[start, end] cut at calendar quarters (longer queries time out on the server)."""
    out, a = [], pd.Timestamp(start)
    while a <= pd.Timestamp(end):
        b = min(a.to_period("Q").end_time.normalize(), pd.Timestamp(end))
        out.append((str(a.date()), str(b.date())))
        a = b + pd.Timedelta(days=1)
    return out


def download(city: str, start: str, end: str, parallel: int = 4, client=None) -> pd.DataFrame:
    from ..ingestion.openaq import OpenAQClient, _fetch_hours_range

    client = client or OpenAQClient(parallel=parallel)
    folder = CACHE / city / "openaq"
    folder.mkdir(parents=True, exist_ok=True)
    sensors = live_sensors(client, CITY_BBOX[city], pd.Timestamp(end))
    if sensors.empty:
        raise LookupError(f"No live NO2 sensors found in {city}.")
    sensors.to_csv(CACHE / city / "live_sensors.csv", index=False)
    jobs = [(int(sid), a, b) for a, b in quarters(start, end) for sid in sensors["sensor_id"]
            if not (folder / f"sensor_{sid}_{a}_{b}.csv.gz").exists()]
    log.info("%s: %d live sensors, %d sensor-quarters to download", city, len(sensors), len(jobs))

    def one(job):
        sid, a, b = job
        try:
            hours = _fetch_hours_range(client, sid, a, b)
        except Exception as exc:  # noqa: BLE001 - one failing quarter must not stop the rest; a rerun retries it
            log.warning("Sensor %s, %s..%s failed: %s", sid, a, b, exc)
            return
        for old in folder.glob(f"sensor_{sid}_{a}_*.csv.gz"):  # the same quarter, downloaded before it was over
            old.unlink()
        hours.to_csv(folder / f"sensor_{sid}_{a}_{b}.csv.gz", index=False)

    with ThreadPoolExecutor(parallel) as pool:
        for i, _ in enumerate(pool.map(one, jobs), 1):
            if i % 25 == 0 or i == len(jobs):
                log.info("%s: %d/%d", city, i, len(jobs))
    return sensors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--city", required=True, choices=sorted(CITY_BBOX))
    parser.add_argument("--start", default="2025-01-01")
    parser.add_argument("--end", default=None, help="default: yesterday (Indian time)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    end = args.end or str((pd.Timestamp.now(tz="Asia/Kolkata") - pd.Timedelta(days=1)).date())
    download(args.city, args.start, end)


if __name__ == "__main__":
    main()
