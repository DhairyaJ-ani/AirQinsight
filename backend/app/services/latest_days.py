"""The days after the bundled maps: 21 December 2026 up to the last satellite pass, kept up to date while the app runs.

``python -m app.services.latest_days`` fetches what is new and makes the maps (about 3 minutes); ``watch`` runs it in the
background. Everything is stored in ``data/latest`` and ``outputs/runs/latest_*``; the bundled periods stay as they are.

The CPCB stations of Mumbai come with them from OpenAQ (about 50 requests a run, whole days only).

Earth Engine is asked once whether anything is new (1 request) and about 10 times when there is; at most ``MAX_RUNS_A_DAY``
runs a day. A day is preliminary until the reprocessed satellite product (about 10 days late) and the ERA5-Land weather
(about 6 days late) are out; until then it uses the near-real-time product and ECMWF forecast weather (Open-Meteo, no key),
shifted to the level of ERA5 on the days that have both.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ml_engine.env import offline, setting
from ml_engine.report.station_check import DAILY_CSVS, MIN_HOURS, STUCK_DAYS, latest_dir, stations

log = logging.getLogger(__name__)

BACKEND = Path(__file__).resolve().parents[2]
BUNDLED = Path("data/test_data/2026")  # its stored run gives the land use and the days before
WEATHER = ("u10", "v10", "sp", "t2m", "ssrd", "tp", "sshf")
LEVEL_DAYS = 20  # days with both weathers that set the shift
CONTEXT_DAYS = 30  # a model run needs about this many days to learn from
IST = timezone(timedelta(hours=5, minutes=30))
PASS_STORED_IST = 17  # o'clock; the pass is at ~13:30 and its data takes a few hours
MAX_RUNS_A_DAY = 4
HOURS_BETWEEN = 3


def home() -> Path:
    return latest_dir()


def _read(name: str) -> dict:
    try:
        return json.loads((home() / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write(name: str, value: dict) -> None:
    home().mkdir(parents=True, exist_ok=True)
    part = home() / f"{name}.part"
    part.write_text(json.dumps(value, indent=1), encoding="utf-8")
    os.replace(part, home() / name)


def preliminary(pollutant: str = "no2") -> list[str]:
    """Stored days whose final data is not out yet."""
    days = _read("days.json")
    if pollutant != "no2":
        return days.get("cams_preliminary", [])
    return sorted(d for d, v in days.get("no2", {}).items() if not _final(v))


def _final(day: dict) -> bool:
    return day["satellite"] == "OFFL" and day["weather"] == "ERA5-Land"


_MONTHS = {  # of the texts that say which days are stored
    "to": "January February March April May June July August September October November December".split(),
    "से": "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split(),
    "ते": "जानेवारी फेब्रुवारी मार्च एप्रिल मे जून जुलै ऑगस्ट सप्टेंबर ऑक्टोबर नोव्हेंबर डिसेंबर".split(),
}
_BUNDLED_UNTIL = re.compile(r"(\b1 \S+) (to|से|ते) 20 (Dec|December|दिसंबर|डिसेंबर) 2026")


def with_latest_day(text: str) -> str:
    """The chat's texts give the bundled period ("1 November to 20 December 2026"); this moves its end to the newest day."""
    newest = max(_read("days.json").get("no2", {}), default=None)
    if not newest or not text:
        return text
    d = pd.Timestamp(newest)

    def until(m: re.Match) -> str:
        month = _MONTHS[m[2]][d.month - 1]
        start = m[1] if d.year == 2026 else f"{m[1]} 2026"
        return f"{start} {m[2]} {d.day} {month[:3] if m[3] == 'Dec' else month} {d.year}"

    return _BUNDLED_UNTIL.sub(until, text)


# ------------------------------------------------------------------------------------------------ inputs
def _open_meteo(start: str, end: str) -> pd.DataFrame:
    """Hourly forecast-model weather at the centre of the city, UTC, in the units of the stored runs."""
    def get(model: str, variables: str) -> dict:
        query = urllib.parse.urlencode({"latitude": 19.09, "longitude": 72.945, "hourly": variables, "start_date": start,
                                        "end_date": end, "wind_speed_unit": "ms", "models": model})
        with urllib.request.urlopen(f"https://historical-forecast-api.open-meteo.com/v1/forecast?{query}", timeout=45) as r:
            return json.load(r)["hourly"]

    h = pd.DataFrame(get("ecmwf_ifs025", "temperature_2m,surface_pressure,wind_speed_10m,wind_direction_10m,shortwave_radiation,precipitation"))
    flux = pd.DataFrame(get("best_match", "sensible_heat_flux,boundary_layer_height"))
    h = h.merge(flux, on="time").set_index("time").apply(pd.to_numeric, errors="coerce")
    h.index = pd.to_datetime(h.index)
    angle = np.radians(h["wind_direction_10m"])
    return pd.DataFrame({
        "u10": -h["wind_speed_10m"] * np.sin(angle), "v10": -h["wind_speed_10m"] * np.cos(angle),
        "sp": h["surface_pressure"] * 100, "t2m": h["temperature_2m"] + 273.15, "ssrd": h["shortwave_radiation"],
        "tp": h["precipitation"], "sshf": h["sensible_heat_flux"], "blh": h["boundary_layer_height"]})


def _at_pass(hourly: pd.DataFrame) -> pd.DataFrame:
    """Daily mean of the hours around the satellite pass, the same hours as ``gee.fetch_era5``."""
    from ml_engine.ingestion.gee import OVERPASS_WINDOW_H, overpass_utc_hour

    hour = hourly.index.hour + hourly.index.minute / 60
    centre = overpass_utc_hour(72.945)
    return hourly[(hour >= centre - OVERPASS_WINDOW_H) & (hour < centre + OVERPASS_WINDOW_H)].resample("D").mean()


def forecast_weather(days: pd.DatetimeIndex, known: xr.Dataset, hourly: pd.DataFrame) -> dict[str, np.ndarray]:
    """Weather of ``days`` on the grid: each cell's ERA5 mean of the last ``LEVEL_DAYS`` known days plus the change the
    forecast model gives against its own mean of those days."""
    level = known.isel(time=slice(-LEVEL_DAYS, None))
    daily = _at_pass(hourly)
    same = daily.reindex(pd.DatetimeIndex(level.time.values)).mean()
    out = {}
    for name in WEATHER:
        change = daily.reindex(days)[name] - (0 if name == "tp" else same[name])
        if change.isna().any():
            raise RuntimeError(f"Forecast weather is missing for {change.index[change.isna()][0].date()}")
        base = 0 * level[name].mean("time").values if name == "tp" else level[name].mean("time").values
        out[name] = (base[None] + change.to_numpy()[:, None, None]).astype(np.float32)
    out["ssrd"] = np.clip(out["ssrd"], 0, None)
    return out


def build_inputs(days: pd.DatetimeIndex, known: xr.Dataset, reprocessed_until: pd.Timestamp, era5_until: pd.Timestamp,
                 hourly: pd.DataFrame) -> xr.Dataset:
    """The model's daily inputs for ``days`` (``known``: those of the days before, all with ERA5 weather)."""
    from ml_engine.config import PipelineConfig
    from ml_engine.ingestion import gee

    grid = _grid()
    cfg = PipelineConfig(bbox=grid.bbox)
    no2, weather = [], []
    for product, part in (("OFFL", days[days <= reprocessed_until]), ("NRTI", days[days > reprocessed_until])):
        if len(part):
            cfg.s5p_product = product
            no2.append(gee.fetch_s5p(part, grid, cfg))
    co = gee.fetch_co(days, grid, cfg, product="NRTI")
    early, late = days[days <= era5_until], days[days > era5_until]
    if len(early):
        weather.append(gee.fetch_era5(early, grid))
    if len(late):
        if len(early):
            known = xr.concat([known[list(WEATHER)], _dataset(early, grid, weather[0])], "time")
        weather.append(forecast_weather(late, known, hourly))
    met = {k: np.concatenate([w[k] for w in weather]) for k in WEATHER}
    return _dataset(days, grid, {"no2": np.concatenate(no2).astype(np.float32), **met, "co": co,
                                 "blh": gee.estimate_blh(met["t2m"], met["u10"], met["v10"])})


def _dataset(days: pd.DatetimeIndex, grid, values: dict[str, np.ndarray]) -> xr.Dataset:
    return xr.Dataset({k: (("time", "y", "x"), v) for k, v in values.items()}, coords={"time": days, "y": grid.y, "x": grid.x})


def _bundled_run() -> Path:
    from ml_engine.service import _files_run_dir

    return _files_run_dir(BUNDLED)


def _grid():
    from ml_engine.grid import GridSpec

    return GridSpec(**json.loads((_bundled_run() / "report.json").read_text())["grids"]["coarse"])


def bundled_inputs() -> xr.Dataset:
    return xr.load_dataset(_bundled_run() / "coarse_raw.nc", engine="h5netcdf").drop_vars("spatial_ref", errors="ignore")


# ------------------------------------------------------------------------------------------------ maps
def make_maps(inputs: xr.Dataset, out: Path) -> None:
    """The usual model run on prepared inputs (land use from the bundled run), written to ``out``."""
    from ml_engine.config import PRETRAINED_SURFACE_MODEL, PipelineConfig
    from ml_engine.pipeline import NO2Pipeline

    run, grid = _bundled_run(), _grid()
    old = json.loads((run / "report.json").read_text())["config"]
    static = xr.load_dataset(run / "static_fine.nc", engine="h5netcdf").drop_vars("spatial_ref", errors="ignore")

    class Prepared(NO2Pipeline):
        def ingest(self, *_, **__):
            self.station_qc = None
            return inputs, static, None, None

    cfg = PipelineConfig(bbox=grid.bbox, coarse_res_deg=grid.res, refine_factor=old["refine_factor"], output_dir=out,
                         model_dir=out / "models", start_date=str(inputs.time.values[0])[:10], end_date=str(inputs.time.values[-1])[:10],
                         surface_model_path=PRETRAINED_SURFACE_MODEL)
    pipeline = Prepared(cfg)
    pipeline.coarse_grid, pipeline.fine_grid = grid, grid.refine(cfg.refine_factor)
    pipeline.run(source="files")


def _newest_on_server(grid) -> dict[str, pd.Timestamp]:
    """Time of the newest image of each product (one request)."""
    import ee

    since = pd.Timestamp.now(tz="UTC").tz_localize(None) - pd.Timedelta(days=45)
    names = {"NRTI": "COPERNICUS/S5P/NRTI/L3_NO2", "OFFL": "COPERNICUS/S5P/OFFL/L3_NO2", "ERA5": "ECMWF/ERA5_LAND/HOURLY"}
    found = ee.Dictionary({k: ee.ImageCollection(v).filterDate(str(since.date()), "2100-01-01").aggregate_max("system:time_start")
                           for k, v in names.items()}).getInfo()
    return {k: pd.Timestamp(found.get(k) or 0, unit="ms") for k in names}


def update() -> bool:
    """Fetches the new days and the final data of older ones; False when there is nothing new."""
    import truststore

    from ml_engine.ingestion import gee

    truststore.inject_into_ssl()
    grid, stored = _grid(), _read("days.json")
    bundled = bundled_inputs()
    first = pd.Timestamp(bundled.time.values[-1]) + pd.Timedelta(days=1)
    gee.initialize()
    newest = _newest_on_server(grid)
    log.info("Newest on Earth Engine: %s", newest)
    day = pd.Timedelta(days=1)
    last = (newest["NRTI"] - pd.Timedelta(hours=9, minutes=30)).normalize()  # the pass over Mumbai is before 09:30 UTC
    reprocessed_until, era5_until = newest["OFFL"].normalize() - day, newest["ERA5"].normalize() - day
    if last < first:
        return False
    days = pd.date_range(first, last)
    status = {str(d.date()): {"satellite": "OFFL" if d <= reprocessed_until else "NRTI",
                              "weather": "ERA5-Land" if d <= era5_until else "forecast"} for d in days}
    had = stored.get("no2", {})
    _cams(first, stored)  # not from Earth Engine; today's forecast hours are replaced by the analysis the next day
    if status == had:
        _write("days.json", {**_read("days.json"), "checked": _now()})
        return False

    path = home() / "inputs.nc"
    kept = xr.load_dataset(path, engine="h5netcdf") if had and path.exists() else None
    todo = pd.DatetimeIndex([d for d in days if kept is None or had.get(str(d.date())) != status[str(d.date())]
                             or not _final(status[str(d.date())])])
    final = [d for d in days if d not in todo]  # unchanged and final: a gap-free start, as the products arrive in order
    before = xr.concat([bundled, kept.sel(time=final)], "time") if final else bundled
    hourly = _open_meteo(str((todo[0] - pd.Timedelta(days=LEVEL_DAYS + 5)).date()), str((last + 2 * day).date()))  # Plume Flow shows the hours after the last pass
    new = build_inputs(todo, before, reprocessed_until, era5_until, hourly)
    latest = xr.concat([kept.sel(time=final), new], "time") if final else new

    # shortcut: the run covers every stored latest day, so it gets slower over months; then bundle them as a period
    context = bundled.isel(time=slice(-max(10, CONTEXT_DAYS - len(days)), None))
    from ml_engine.service import RUNS_ROOT

    run = RUNS_ROOT / f"latest_{datetime.now():%Y%m%d%H%M%S}"
    make_maps(xr.concat([context, latest], "time").astype(np.float32), run)
    _claim_only(run, days)
    _publish(latest, run, grid)
    _store_wind(hourly)
    _write("days.json", {**_read("days.json"), "no2": status, "updated": _now(), "checked": _now()})
    for old in sorted(RUNS_ROOT.glob("latest_*"))[:-2]:  # the one before stays for requests that still read it
        shutil.rmtree(old, ignore_errors=True)
    return True


PARAMETERS = {"no2": 5, "pm25": 2}  # OpenAQ's numbers
HIGHEST = {"no2": 500, "pm25": 900}  # ug/m3; more is a broken sensor


def update_stations(client=None, today: str | None = None) -> None:
    """Hourly NO2 and PM2.5 of Mumbai's stations for the whole days after the bundled ones: stations.csv, and daily NO2 in stations_no2_daily.csv"""
    from ml_engine.forecasting.hindcast_data import CITY_BBOX
    from ml_engine.ingestion.openaq import OpenAQClient, _fetch_hours_range

    client = client or OpenAQClient()
    path, day = home() / "stations.csv", pd.Timedelta(days=1)
    today = today or datetime.now(IST).date().isoformat()  # not over yet: its average would be too early
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["date", "hour", "sensor_id", "no2", "pm25"])
    bundled_end = pd.Timestamp(pd.read_csv(DAILY_CSVS[-1])["date"].max())
    first = bundled_end + day if old.empty else max(bundled_end + day, pd.Timestamp(old["date"].max()) - 3 * day)  # late readings
    start = str(first.date())
    west, south, east, north = CITY_BBOX["mumbai"]
    places = client.get("/locations", {"bbox": f"{west},{south},{east},{north}", "limit": 1000})["results"]
    known, found = set(stations()["sensor_id"]), []
    for place in places:
        sensors = {k: [s["id"] for s in place["sensors"] if s["parameter"]["id"] == n] for k, n in PARAMETERS.items()}
        owner = next((i for i in sensors["no2"] if i in known), None)
        if owner is None or ((place.get("datetimeLast") or {}).get("local") or "")[:10] < start:
            continue
        for column, ids in sensors.items():
            for sensor in [owner] if column == "no2" else ids[:1]:
                h = _fetch_hours_range(client, sensor, str((first - day).date()), today).rename(columns={"no2": "value"})
                h = h[(h["value"] > 0) & (h["value"] <= HIGHEST[column])].drop_duplicates("date").sort_values("date")
                h = h[h.groupby((h["value"] != h["value"].shift()).cumsum())["value"].transform("size") < STUCK_DAYS]
                found.append(pd.DataFrame({"date": h["date"].str[:10], "hour": h["date"].str[11:13].astype(int), "sensor_id": owner, "what": column, "value": h["value"]}))
    if not found or not sum(map(len, found)):
        return
    new = pd.concat(found).pivot_table(index=["date", "hour", "sensor_id"], columns="what", values="value").reindex(columns=["no2", "pm25"]).reset_index()
    new = new[(new["date"] >= start) & (new["date"] < today)]
    both = pd.concat([f for f in (new, old) if len(f)]).drop_duplicates(["date", "hour", "sensor_id"]).sort_values(["date", "hour", "sensor_id"])
    daily = both.dropna(subset="no2").groupby(["sensor_id", "date"])["no2"].agg(["mean", "size"]).reset_index()
    daily = daily[daily["size"] >= MIN_HOURS].rename(columns={"mean": "no2"})[["sensor_id", "date", "no2"]].round(1)
    _write_csv("stations_no2_daily.csv", daily)
    _write_csv("stations.csv", both)


def _write_csv(name: str, d: pd.DataFrame) -> None:
    d.to_csv(home() / f"{name}.part", index=False)
    os.replace(home() / f"{name}.part", home() / name)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _store_wind(hourly: pd.DataFrame) -> None:
    """Plume Flow's hourly wind after the bundled file, shifted to its ERA5 level for each hour of the day."""
    from app.services.upload_data import WIND_FILE

    era5 = pd.read_csv(WIND_FILE, parse_dates=["time_utc"]).set_index("time_utc")[["u10", "v10"]]
    wind = hourly[["u10", "v10"]]
    path, now = home() / "wind.csv", (wind + _hourly_shift(era5, wind, wind.index)).assign(blh=hourly["blh"])
    now = now[now.index > era5.index.max()].rename_axis("time_utc")
    if path.exists():  # hours before this download
        old = pd.read_csv(path, parse_dates=["time_utc"]).set_index("time_utc")
        now = pd.concat([old[old.index < now.index.min()], now])
    now.to_csv(path)


def _hourly_shift(era5: pd.DataFrame, wind: pd.DataFrame, at: pd.DatetimeIndex) -> pd.DataFrame:
    gap = (era5 - wind).dropna()
    path = home() / "wind_shift.json"  # kept for the time when the downloads no longer reach back to the bundled days
    if len(gap) >= 24 * 5:
        by_hour = gap.groupby(gap.index.hour).mean()
        path.write_text(by_hour.to_json())
    else:
        by_hour = pd.DataFrame(json.loads(path.read_text()))
        by_hour.index = by_hour.index.astype(int)
    return by_hour.reindex(at.hour).set_axis(at)


def _claim_only(run: Path, days: pd.DatetimeIndex) -> None:
    """The run also holds older days to learn from; their maps stay those of the bundled run."""
    path = run / "report.json"
    report = json.loads(path.read_text())
    report["config"]["start_date"] = str(days[0].date())
    path.write_text(json.dumps(report, indent=1))


def _publish(latest: xr.Dataset, run: Path, grid) -> None:
    from app.services.upload_data import as_tif
    import rasterio

    folder = home() / "NO2"
    folder.mkdir(parents=True, exist_ok=True)
    part = home() / "inputs.nc.part"
    latest.to_netcdf(part, engine="h5netcdf")
    os.replace(part, home() / "inputs.nc")
    (folder / "run.part").write_text(run.name)
    os.replace(folder / "run.part", folder / "run.txt")  # first, so that no new day is listed without its maps
    transform = rasterio.Affine(grid.res, 0, grid.west, 0, -grid.res, grid.north)
    for t in latest.time.values:
        target = folder / f"no2_raw_coarse_{str(t)[:10]}.tif"
        target.with_suffix(".part").write_bytes(as_tif(latest["no2"].sel(time=t).values, transform))
        os.replace(target.with_suffix(".part"), target)


def _cams(first: pd.Timestamp, stored: dict) -> None:
    """The five other pollutants (CAMS, by Open-Meteo) up to today; a day counts as final once it is over."""
    from scripts.acquire_pollutant_samples import POLLUTANT_CONFIGS, acquire_and_convert

    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    start = min([pd.Timestamp(d) for d in stored["cams_preliminary"]], default=first) if stored.get("cams_preliminary") else first
    with tempfile.TemporaryDirectory() as tmp:
        acquire_and_convert(Path(tmp), str(start.date()), str(today.date()))
        for name in POLLUTANT_CONFIGS:
            (home() / name).mkdir(parents=True, exist_ok=True)
            for path in (Path(tmp) / name).glob("*.tif"):
                part = home() / name / f"{path.stem}.part"
                shutil.copyfile(path, part)
                os.replace(part, home() / name / path.name)
    _write("days.json", {**_read("days.json"), "cams_preliminary": [str(today.date())]})


# ------------------------------------------------------------------------------------------------ in the background
def due(now: datetime | None = None) -> bool:
    """Whether a run may find something new and the day's allowance is not used up."""
    if (setting("LATEST_DATA", "on") or "").lower() in ("off", "false", "0", "no") or offline() or not setting("EE_PROJECT"):
        return False
    now = now or datetime.now(timezone.utc)
    runs = [datetime.fromisoformat(t) for t in _read("runs.json").get("started", [])]
    if runs and now - max(runs) < timedelta(hours=HOURS_BETWEEN):
        return False
    if sum(now - t < timedelta(days=1) for t in runs) >= MAX_RUNS_A_DAY:
        return False
    local = now.astimezone(IST)
    expected = (local if local.hour >= PASS_STORED_IST else local - timedelta(days=1)).date().isoformat()
    days = _read("days.json")
    checked = days.get("checked")
    return (max(days.get("no2", {}), default="") < expected or not checked
            or (bool(preliminary()) and now - datetime.fromisoformat(checked) > timedelta(days=1)))


def _started() -> None:
    runs = _read("runs.json").get("started", [])
    _write("runs.json", {"started": [*runs[-20:], _now()]})


def forget() -> None:
    """Drops what the app keeps in memory about the stored days."""
    from app.services import flight_service, map_picture, simulator_service, site_evidence, upload_data
    from ml_engine.report import station_check, station_hours

    for cached in (site_evidence._days, site_evidence._mixing_height, upload_data._stored_day, simulator_service._load_surface_map, upload_data.plume_day, upload_data.hourly_wind,
                   flight_service.simulator_targets, map_picture.map_png, station_check._stored, station_hours._store, station_hours._pair,
                   station_hours.pm25_days, station_hours.seasons):
        cached.cache_clear()


def warm() -> None:
    """Works out what the pages ask first on the day they open on, so that the first visitor does not wait for it."""
    from app.agent import rewrite
    from app.services import site_evidence, upload_data

    if day := upload_data.default_date():
        lat, lon = 19.0269, 72.8383  # Shivaji Park, where the map opens; the simulator uses the same day
        site_evidence._days("no2")
        site_evidence.limit_check(lat, lon, day, None)
        site_evidence.cell_drivers(lat, lon, day)
        upload_data.point_forecast(lat, lon, day)
    rewrite.spelling("")  # loads the chat's language model; after the maps, as both at once can crash a Mac (two OpenMP libraries)


LOW_PRIORITY = [] if os.name == "nt" else ["nice", "-n", "10"]  # Windows has a flag for it instead, see watch()


def watch() -> None:
    """Runs for as long as the app does, in a thread of its own."""
    seen, child = None, None
    while True:
        try:
            changed = [p.stat().st_mtime for n in ("days.json", "stations.csv") if (p := home() / n).exists()]
            if changed != seen:
                seen = changed
                forget()
                warm()
            if (child is None or child.poll() is not None) and due():
                with open(_log_file(), "ab") as out:  # a process of its own at low priority: the pages stay quick
                    child = subprocess.Popen([*LOW_PRIORITY, sys.executable, "-m", "app.services.latest_days"], cwd=BACKEND, stdout=out, stderr=out,
                                             creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        except Exception:
            log.exception("The check for new satellite days failed")
        time.sleep(60)


def _log_file() -> Path:
    home().mkdir(parents=True, exist_ok=True)
    return home() / "update.log"


def start() -> None:
    threading.Thread(target=watch, name="latest-days", daemon=True).start()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    lock = home() / "running"
    home().mkdir(parents=True, exist_ok=True)
    if lock.exists() and time.time() - lock.stat().st_mtime > 3600:
        lock.unlink()  # left by a run that was stopped
    try:
        lock.touch(exist_ok=False)
    except FileExistsError:
        log.info("Another run is busy")
        return 0
    try:
        _started()
        try:  # on its own: the maps do not wait for a slow OpenAQ, nor the readings for Earth Engine
            update_stations()
        except Exception:
            log.exception("No new station readings this time; the stored ones stay")
        log.info("New days stored" if update() else "Nothing new")
        return 0
    except Exception:
        log.exception("No new days this time; the stored ones stay")
        return 1
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
