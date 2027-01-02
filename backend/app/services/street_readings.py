"""Street readings that someone uploads for a day we have a map of: at that spot they replace the map's estimate.

One file per day in ``data/street`` (not in git: the positions can be private), one row per spot and hour."""

import io
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from app.services import upload_data
from ml_engine.report.station_check import MIN_HOURS

MAX_BYTES = 5 * 1024 * 1024
CELL = 0.0025  # degrees, one cell of the 250 m map: readings this close belong to one spot
HIGHEST = 500  # ug/m3; more is a broken sensor, the same rule as for the CPCB stations
LIMIT = 80  # India's 24-hour limit
TEXT = {
    "en": ("Uploaded street readings that day, not from an official station (hours measured in brackets): {l}.", "Above India's 24-hour limit of 80 at: {l}."),
    "hi": ("उस दिन की अपलोड की गई सड़क की रीडिंग, किसी सरकारी स्टेशन की नहीं (कोष्ठक में मापे गए घंटे): {l}।", "भारत की 24 घंटे की सीमा 80 से ऊपर: {l}।"),
    "mr": ("त्या दिवसाच्या अपलोड केलेल्या रस्त्यावरील नोंदी, अधिकृत केंद्राच्या नाहीत (कंसात मोजलेले तास): {l}.", "भारताच्या 24 तासांच्या 80 या मर्यादेपेक्षा जास्त: {l}."),
}
COLUMNS = ["lat", "lon", "hour", "no2", "name"]


def home() -> Path:
    return Path(os.environ.get("STREET_DATA_DIR") or Path(__file__).resolve().parents[2] / "data/street")


def _stored(date: str) -> pd.DataFrame:
    path = home() / f"{date}.csv"
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) or not path.exists():  # the date can come straight from a request
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, keep_default_na=False, dtype={"name": str})


def _cells(d: pd.DataFrame) -> list[pd.Series]:
    return [np.floor(d["lat"].astype(float) / CELL), np.floor(d["lon"].astype(float) / CELL)]


def save(content: bytes) -> dict:
    """Checks and stores a CSV with time (Indian), lat, lon, no2 (ug/m3) and, if wanted, name. ValueError says what is wrong with it."""
    try:
        d = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)
    except (ValueError, UnicodeDecodeError) as exc:  # pandas' own parser errors are ValueErrors
        raise ValueError("This is not a readable CSV file.") from exc
    d.columns = [str(c).strip().lower() for c in d.columns]
    if missing := [c for c in ("time", "lat", "lon", "no2") if c not in d.columns]:
        raise ValueError(f"The CSV needs the columns time, lat, lon and no2 (µg/m³). Missing: {', '.join(missing)}.")
    if d.columns.duplicated().any():
        raise ValueError("Two columns have the same name.")
    clock = d["time"].str.extract(r"^\s*(\d{4}-\d{2}-\d{2})[ T](\d{2}):\d{2}(?::\d{2}(?:\.\d+)?)?(?:\+05:30)?\s*$")
    when = pd.to_datetime(clock[0], format="%Y-%m-%d", errors="coerce")
    d = pd.DataFrame({"date": when.dt.strftime("%Y-%m-%d"), "hour": pd.to_numeric(clock[1]),
                      **{c: pd.to_numeric(d[c], errors="coerce") for c in ("lat", "lon", "no2")},
                      "name": d["name"].map(lambda n: re.sub(r"[^\w .,()-]", "", n).strip()[:40]) if "name" in d else ""})
    total = len(d)
    d = d[d["date"].notna() & d["hour"].between(0, 23) & d["no2"].gt(0) & d["no2"].le(HIGHEST)
          & np.isfinite(d["lat"]) & np.isfinite(d["lon"])]
    inside = {c: upload_data.covers((c[1] * CELL, c[0] * CELL) * 2) for c in set(zip(*_cells(d)))}  # per spot: a long file has many rows
    d = d[np.array([inside[c] for c in zip(*_cells(d))], dtype=bool)]
    if d.empty:
        raise ValueError(f"No usable reading: each row needs a time like 2026-12-30 14:05 (Indian time), a place in Mumbai and NO₂ above 0 and up to {HIGHEST} µg/m³.")
    known = d["date"].isin(upload_data.available_dates())
    if not known.any():
        raise ValueError(f"We have no map of {', '.join(sorted(d['date'].unique())[:3])}, so there is nothing to correct.")
    d = d[known]
    home().mkdir(parents=True, exist_ok=True)
    for date, day in d.groupby("date"):
        spots = day.groupby([*_cells(day), "hour"], as_index=False).agg(lat=("lat", "mean"), lon=("lon", "mean"), no2=("no2", "mean"), name=("name", "first"))
        old = _stored(date)
        both = pd.concat([old, spots[COLUMNS]]) if len(old) else spots[COLUMNS]
        both = both[~both.assign(a=_cells(both)[0], b=_cells(both)[1]).duplicated(["a", "b", "hour"], keep="last")]  # a second upload corrects the first
        part = home() / f"{date}.{os.getpid()}.part"
        both.round({"lat": 5, "lon": 5, "no2": 1}).to_csv(part, index=False)
        part.replace(home() / f"{date}.csv")  # readers never see half a file
    days = sorted(d["date"].unique())
    return {"days": [{"date": day, "spots": readings_of(day)} for day in days], "used": len(d), "left_out": total - len(d)}


def readings_of(date: str) -> list[dict]:
    """Every spot of one day: {"station", "lat", "lon", "value": mean of its hours, "hours": how many, "by_hour": 24 values, "uploaded": True}"""
    d = _stored(date)
    out = []
    for _, spot in d.groupby(_cells(d)) if len(d) else ():
        by_hour = spot.groupby("hour")["no2"].mean()
        out.append({"station": next((n for n in spot["name"] if n), "Uploaded reading"), "lat": round(float(spot["lat"].mean()), 5), "lon": round(float(spot["lon"].mean()), 5),
                    "value": round(float(by_hour.mean())), "hours": len(by_hour), "uploaded": True,
                    "by_hour": [round(float(by_hour[h])) if h in by_hour else None for h in range(24)]})
    return out


def whole_day(spot: dict) -> bool:
    return spot["hours"] >= MIN_HOURS


def in_area(date: str, bbox: tuple[float, float, float, float]) -> list[dict]:
    """The day's spots inside (west, south, east, north), highest first."""
    west, south, east, north = bbox
    return sorted((s for s in readings_of(date) if west <= s["lon"] <= east and south <= s["lat"] <= north), key=lambda s: -s["value"])


def over(date: str, bbox: tuple[float, float, float, float]) -> list[dict]:
    """Spots above the 24-hour limit that were measured long enough to say so."""
    return [s for s in in_area(date, bbox) if whole_day(s) and s["value"] > LIMIT]


def text(date: str, bbox: tuple[float, float, float, float], language: str = "en", between: str = " ") -> str:
    """The same in one or two sentences for the chat and the PDFs; empty without uploaded readings in the area. The chat puts them on
    two lines (``between``), as it translates line by line."""
    spots = in_area(date, bbox)
    if not spots:
        return ""
    said, above = TEXT.get(language, TEXT["en"])
    names = ", ".join(f"{s['station']} {s['value']} µg/m³ ({s['hours']} h)" for s in spots[:3]) + (f", +{len(spots) - 3}" if len(spots) > 3 else "")
    high = over(date, bbox)
    return said.format(l=names) + (between + above.format(l=", ".join(s["station"] for s in high[:3])) if high else "")


def remove(date: str) -> bool:
    path = home() / f"{date}.csv"
    found = path.exists()
    path.unlink(missing_ok=True)
    return found
