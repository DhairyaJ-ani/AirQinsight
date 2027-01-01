"""The days after the bundled maps: when they are fetched, how they are marked, and that they join the others."""
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from app.services import latest_days, upload_data

NIGHT = datetime(2027, 1, 1, 15, 0, tzinfo=timezone.utc)  # 20:30 in Mumbai: that day's pass is out


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("LATEST_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(latest_days, "setting", lambda name, default=None: "x" if name == "EE_PROJECT" else default)
    monkeypatch.setattr(latest_days, "offline", lambda: False)
    yield tmp_path
    upload_data.hourly_wind.cache_clear()


def _days(home, checked=NIGHT, **no2):
    days = {d.replace("_", "-").strip("d"): {"satellite": s, "weather": w} for d, (s, w) in no2.items()}
    (home / "days.json").write_text(json.dumps({"no2": days, "checked": checked.isoformat(), "cams_preliminary": ["2027-01-01"]}))


def test_due_only_for_something_new_and_within_the_allowance(home):
    assert latest_days.due(NIGHT)  # nothing stored yet
    _days(home, d2027_01_01=("OFFL", "ERA5-Land"))
    assert not latest_days.due(NIGHT + timedelta(hours=1)) and latest_days.due(NIGHT + timedelta(days=1))
    _days(home, d2027_01_01=("NRTI", "forecast"))  # final data is looked for once a day
    assert not latest_days.due(NIGHT + timedelta(hours=4)) and latest_days.due(NIGHT + timedelta(hours=25))
    (home / "days.json").unlink()
    (home / "runs.json").write_text(json.dumps({"started": [(NIGHT - timedelta(hours=h)).isoformat() for h in (4, 8, 12, 16)]}))
    assert not latest_days.due(NIGHT)  # four runs in the last 24 hours


def test_off_switch(home, monkeypatch):
    monkeypatch.setattr(latest_days, "setting", lambda name, default=None: "off" if name == "LATEST_DATA" else "x")
    assert not latest_days.due(NIGHT)


def test_a_day_is_final_only_with_both_final_products(home):
    _days(home, d2026_12_21=("OFFL", "ERA5-Land"), d2026_12_22=("NRTI", "ERA5-Land"), d2026_12_31=("NRTI", "forecast"))
    assert latest_days.preliminary() == ["2026-12-22", "2026-12-31"] and latest_days.preliminary("pm25") == ["2027-01-01"]


def test_chat_texts_name_the_newest_day(home):
    text = "Mumbai, 1 November to 31 December 2025 and 1 November to 20 December 2026. On 20 December 2026 it was 30."
    assert latest_days.with_latest_day(text) == text
    _days(home, d2027_01_01=("NRTI", "forecast"))
    assert latest_days.with_latest_day(text) == ("Mumbai, 1 November to 31 December 2025 and 1 November 2026 to 1 January 2027. "
                                                 "On 20 December 2026 it was 30.")
    assert latest_days.with_latest_day("1 नवंबर से 20 दिसंबर 2026") == "1 नवंबर 2026 से 1 जनवरी 2027"


def test_forecast_weather_keeps_the_era5_level_and_follows_the_change():
    known = latest_days.bundled_inputs()
    hours = pd.date_range("2026-11-25", "2026-12-21 23:00", freq="h")
    hourly = pd.DataFrame({k: 1.0 for k in latest_days.WEATHER}, index=hours)
    hourly.loc["2026-12-21"] = 3.0
    out = latest_days.forecast_weather(pd.DatetimeIndex(["2026-12-21"]), known, hourly)
    expected = known["u10"].isel(time=slice(-latest_days.LEVEL_DAYS, None)).mean("time").values + 2
    assert np.allclose(out["u10"][0], expected, atol=1e-4)
    with pytest.raises(RuntimeError):
        latest_days.forecast_weather(pd.DatetimeIndex(["2026-12-22"]), known, hourly)


def test_latest_days_join_the_calendar(home):
    arr, t, _ = upload_data.read_day("2026-12-19")
    (home / "NO2").mkdir()
    (home / "NO2" / "run.txt").write_text("latest_none")
    (home / "NO2" / "no2_raw_coarse_2026-12-31.tif").write_bytes(upload_data.as_tif(arr, t))
    _days(home, d2026_12_31=("NRTI", "forecast"))
    assert upload_data.available_dates()[-1] == upload_data.default_date() == "2026-12-31"
    assert upload_data.dataset_id("no2", "2026-12-31") == "no2_latest" and upload_data.dataset_id("no2", "2026-12-19") == "no2_50day_2026"


def test_a_day_after_the_scored_periods_uses_the_newest_score():
    from ml_engine.report import accuracy

    assert accuracy.score_of("2027-01-01") == accuracy.score_of("2026-12-20") != accuracy.score_of("2025-12-20")
