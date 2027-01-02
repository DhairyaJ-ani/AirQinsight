"""The mobile unit's cleaning and chance test, on small made-up data."""
import importlib.util
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.services import drive_sections
from ml_engine.mobile import calibrate
from ml_engine.mobile import drive as unit
from ml_engine.mobile.drive import chance, clean, main

REPO = Path(__file__).parents[2]
TRIPS = ["19:30-19:50", "19:50-20:10"]


def drive(rows=1200):
    """40 minutes at one row every 2 s; the last 15 minutes are after the warm-up (rows 750 on)."""
    wiggle = np.random.default_rng(1).normal(0, 0.005, rows)
    return pd.DataFrame({
        "time": pd.date_range("2027-01-01T19:00+05:30", periods=rows, freq="2s").map(lambda t: t.isoformat()),
        "lat": 19.05, "lon": 72.88, "gps_accuracy_m": 5.0, "gps_age_s": 0.5, "speed_kmh": 20.0,
        "no2_v": 1.1 + wiggle, "co_v": 2.8 + wiggle, "nh3_v": 2.6 + wiggle, "temp_c": 32.0, "rh_pct": 42.0, "trip": 1})


def test_stuck_sensor_and_bad_gps_are_removed_and_counted():
    df = drive()
    df.loc[800:839, "no2_v"] = 1.2  # 78 s the same
    df.loc[900:919, "no2_v"] = 1.2  # 38 s the same is allowed
    df.loc[950, "no2_v"] = 3.3
    df.loc[960, "lat"] = 28.6  # Delhi
    df.loc[961, "gps_accuracy_m"] = 80
    df.loc[962, "gps_age_s"] = 9
    df.loc[810, "gps_age_s"] = 9  # two reasons, counted once
    df.loc[970, ["lat", "lon", "gps_accuracy_m", "gps_age_s"]] = np.nan
    before = df.copy()
    out, counts = clean(df)
    assert counts["removed"] == {"time_repeats_or_goes_back": 0, "outside_mumbai": 1, "gps_worse_than_25_m_or_older_than_5_s": 3,
                                 "no2_v_broken_or_missing": 40, "warm_up_first_25_min": 750}
    assert counts["any_reason"]["no2_v_broken_or_missing"] == 41
    assert len(out) == counts["kept"] == 1200 - 794 and counts["kept_without_position"] == 1
    assert not set(out.index) & {*range(840 - 40, 840), 950, 960, 961, 962} and set(range(900, 920)) <= set(out.index)
    pd.testing.assert_frame_equal(df, before)


def test_stuck_co_keeps_the_no2_of_the_row():
    df = drive()
    df.loc[800:839, "co_v"] = 2.8
    out, counts = clean(df)
    assert counts["co_v_blanked"] == 40 and out.loc[800:839, "co_v"].isna().all() and len(out) == 450


def test_short_peak_is_marked_and_kept():
    df = drive()
    df.loc[1000:1002, "no2_v"] = [1.3, 1.5, 1.35]
    out, _ = clean(df)
    assert out.loc[1000:1002, "no2_v"].tolist() == [1.3, 1.5, 1.35] and out.loc[1000:1002, "peak"].all()
    assert out["peak"].sum() < 6


def test_repeated_and_backward_times_are_removed():
    df = drive()
    df.loc[900, "time"] = df.loc[899, "time"]
    df.loc[950, "time"] = df.loc[940, "time"]
    out, counts = clean(df)
    assert counts["removed"]["time_repeats_or_goes_back"] == 2 and not {900, 950} & set(out.index) and 951 in out.index


def test_chance_is_high_for_smooth_noise_and_low_for_a_planted_stretch():
    rng = np.random.default_rng(0)
    smooth = np.array([np.roll(np.arange(12) < 7, k) for k in (0, 3, 8)])  # long waves that share no place
    planted = np.tile(np.isin(np.arange(12), [0, 4, 5, 6, 9]), (3, 1))  # one shared stretch of three
    noise, real = chance(smooth, rng), chance(planted, rng)
    assert noise["share_of_shifts_with_run"] > 0.2
    assert real["share_of_shifts_with_run"] < 0.05 and real["observed_longest_run"] == 3


def test_date_must_be_a_real_date():
    for bad in ("../../.env", "2027-02-30"):
        with pytest.raises(ValueError):
            main(bad)


@pytest.fixture
def exported(tmp_path, monkeypatch):
    """The unit's own program exports two made-up trips along the road, after 30 minutes parked; the evening before is in its database too."""
    spec = importlib.util.spec_from_file_location("pi_drive", REPO / "edge/airquality/drive.py")
    pi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pi)
    for name, path in (("DATA", tmp_path), ("PHOTOS", tmp_path / "photos"), ("DB", tmp_path / "airq.db")):
        monkeypatch.setattr(pi, name, str(path))
    monkeypatch.setattr(unit, "DRIVES", tmp_path)
    monkeypatch.setattr(calibrate, "DRIVES", tmp_path)
    monkeypatch.setattr(calibrate, "CALIBRATION", tmp_path / "calibration.json")
    monkeypatch.setattr(drive_sections, "DRIVES", tmp_path)
    rng, rows = np.random.default_rng(1), []
    for i, t in enumerate(pd.date_range("2027-01-01T13:30:00Z", periods=2100, freq="2s")):  # 19:00 in Mumbai
        along = max(0, i - 900) % 600 / 600  # 0 to 1 on each trip
        rows.append((t.isoformat(timespec="milliseconds"), 2.8 + rng.normal(0, 0.01), 1.1 + 0.1 * along + rng.normal(0, 0.005), 2.6 + rng.normal(0, 0.01),
                     30 + rng.normal(0, 0.1), 50 + rng.normal(0, 0.1), 19.047 + 0.005 * along, 72.868 + 0.018 * along, 5, None if i < 900 else 8 + rng.normal(0, 1), 0.5))
    rows.append(("2026-12-31T13:30:00.000+00:00", 2.8, 1.1, 2.6, 30, 50, 19.05, 72.87, 5, 8, 0.5))
    db = pi.connect()
    with db:
        db.executemany("INSERT INTO readings(utc,co_v,no2_v,nh3_v,temp_c,rh,lat,lon,gps_acc_m,speed_mps,gps_age_s) VALUES(?,?,?,?,?,?,?,?,?,?,?)", rows)
    pi.export(str(tmp_path / "2027-01-01_raw.csv"))
    return tmp_path


def test_the_units_own_export_becomes_road_sections(exported, capsys):
    before = (exported / "2027-01-01_raw.csv").read_bytes()
    raw = unit.name_trips(unit.read_raw(exported / "2027-01-01_raw.csv"), "2027-01-01", TRIPS)
    assert len(raw) == 2100 and raw["time"][0] == "2027-01-01T19:00:00.000+05:30" and raw["trip"].value_counts().to_dict() == {0: 900, 1: 600, 2: 600}
    assert raw["speed_kmh"][0] == 0 and raw["speed_kmh"][900:].mean() == pytest.approx(8 * 3.6, abs=0.5)
    main("2027-01-01", *TRIPS)
    shown = drive_sections.sections_of("2027-01-01")
    assert len(shown) > 10 and {s["unit"] for s in shown} == {"% vs trip"}
    table = pd.read_csv(exported / "2027-01-01_sections.csv")
    assert table["pct_vs_trip"].iloc[-1] > table["pct_vs_trip"].iloc[0] + 5 and [s["value"] for s in shown] == pytest.approx(table["pct_vs_trip_adjusted"].tolist(), abs=0.06)
    assert "uncalibrated" in capsys.readouterr().out and (exported / "2027-01-01_raw.csv").read_bytes() == before
    assert len(calibrate.unit_hours(unit.read_raw(exported / "2027-01-01_raw.csv"), "2027-01-01T19:00", "2027-01-01")) == 0  # 70 minutes, the first 25 are warm-up: no hour has 45


def test_a_passed_calibration_gives_sections_in_ugm3_inside_its_range(exported, monkeypatch):
    cal = {"a": -500, "b": 500, "c": 0, "d": 0, "rmse": 9, "ranges": {"no2_v": [1.0, 1.15], "temp_c": [20, 40], "rh_pct": [40, 60], "no2": [20, 90]}}
    monkeypatch.setattr(calibrate, "load", lambda: cal)
    main("2027-01-01", *TRIPS)
    table = pd.read_csv(exported / "2027-01-01_sections.csv")
    assert table["no2_ugm3"].notna().any() and table["no2_ugm3"].isna().any() and table["no2_ugm3"].max() <= 75
    shown = drive_sections.sections_of("2027-01-01")
    assert len(shown) == table["no2_ugm3"].notna().sum() and {(s["unit"], s["error"]) for s in shown} == {("µg/m³", 9)}

    cal["ranges"]["temp_c"] = [0, 10]  # a drive wholly outside the range stays in %
    main("2027-01-01", *TRIPS)
    assert {s["unit"] for s in drive_sections.sections_of("2027-01-01")} == {"% vs trip"}


def _changed(folder, change):
    path = folder / "2027-01-01_raw.csv"
    change(pd.read_csv(path)).to_csv(path, index=False)


@pytest.mark.parametrize("change", [
    lambda d: d.assign(lat=19.05 + (d["lon"] - 72.868) * 3, lon=72.90),  # north-south, east of the known road
    lambda d: d.assign(lat=19.03 + (d.index % 600) / 600 * 0.05, lon=72.875 + 0.0005 * np.sin(d.index / 40)),  # north-south, across it
    lambda d: d.assign(lat=d["lat"] + 0.07, lon=d["lon"] - 0.03),  # Andheri
])
def test_another_road_is_refused_and_writes_nothing(exported, change):
    _changed(exported, change)
    with pytest.raises(SystemExit, match="Sion to Chembur"):
        main("2027-01-01", *TRIPS)
    assert not list(exported.glob("*_sections.csv")) and not list(exported.glob("*_checks.json"))


def test_a_log_that_starts_while_driving_still_gives_sections(exported, capsys):
    _changed(exported, lambda d: d[900:])
    main("2027-01-01", *TRIPS)
    assert "Early rise: not settled" in capsys.readouterr().out and len(drive_sections.sections_of("2027-01-01")) > 10


def test_the_error_travels_with_the_values_and_not_with_the_calibration_file(exported, monkeypatch):
    cal = {"a": -500, "b": 500, "c": 0, "d": 0, "rmse": 9.04, "ranges": {"no2_v": [0, 3], "temp_c": [0, 50], "rh_pct": [0, 90], "no2": [0, 900]}}
    monkeypatch.setattr(calibrate, "load", lambda: cal)
    main("2027-01-01", *TRIPS)
    monkeypatch.setattr(calibrate, "load", lambda: None)  # a colleague's computer
    assert {(s["unit"], s["error"]) for s in drive_sections.sections_of("2027-01-01")} == {("µg/m³", 9.0)}
    main("2027-01-01", *TRIPS)  # checked again without a calibration
    assert {(s["unit"], s["error"]) for s in drive_sections.sections_of("2027-01-01")} == {("% vs trip", None)}


@pytest.mark.parametrize("column, row", [("temp_c", 1500), ("rh", 1500), ("co_v", 1500), ("no2_v", 100), ("no2_v", 1500)])
def test_one_failed_read_does_not_stop_the_check(exported, column, row):
    _changed(exported, lambda d: d.assign(**{column: d[column].where(d.index != row)}))
    main("2027-01-01", *TRIPS)
    assert len(drive_sections.sections_of("2027-01-01")) > 10


def test_a_sensor_that_failed_all_the_time_is_named(exported):
    _changed(exported, lambda d: d.assign(temp_c=np.nan))
    with pytest.raises(SystemExit, match="No result for: .*temp"):
        main("2027-01-01", *TRIPS)


def test_sections_with_a_gap_between_them_are_not_a_run(monkeypatch):
    road = np.repeat(np.arange(12), 40)
    d = pd.DataFrame({"s": np.tile(road, 2) * 200 + 50, "trip": np.repeat([1, 2], len(road))})
    d["adj"] = np.where(pd.Series(d["s"] // 200).isin([3, 4, 6]), 5.0, -5.0)
    d = d[~((d["trip"] == 2) & (d["s"] // 200 == 5))]  # trip 2 has no readings in section 5
    assert unit.shared_runs(d, "adj", np.random.default_rng(0))["observed_longest_run"] == 2


def test_trips_on_different_parts_of_the_road_still_give_sections(exported, capsys):
    _changed(exported, lambda d: d[(d.index < 900) | (d.index < 1500) & (d["lon"] >= 72.8761) | (d.index >= 1500) & (d["lon"] < 72.8735)])
    main("2027-01-01", *TRIPS)
    out = capsys.readouterr().out
    assert "share too few sections" in out and "Repeatedly higher stretch: not tested" in out and len(drive_sections.sections_of("2027-01-01")) > 10


def test_the_phone_page_sends_photos_without_their_position():
    import re
    code = (REPO / "edge/airquality/drive.py").read_text()
    assert re.search(r'path == "/photo".*?reply\(200, without_exif\(f\.read\(\)\)', code, re.DOTALL)  # piexif itself runs in `drive.py check`, on the Pi


@pytest.mark.parametrize("trips, message", [([], "Name the trips"), (["19:30"], "is not a trip"), (["02:00-03:00"], "no readings"), (["19:30-19:50", "19:40-20:00"], "overlaps")])
def test_wrong_trip_times_are_refused(exported, trips, message):
    with pytest.raises(SystemExit, match=message):
        main("2027-01-01", *trips)


@pytest.mark.parametrize("path, ignored", [
    ("2027-01-01_raw.csv", True), ("backend/data/drives/2027-01-01_raw.csv", True), ("backend/data/drives/calibration.json", True), ("backend/data/drives/2027-01-01_sections.csv", False),
    ("edge/drive-data/data/airq.db", True), ("edge/drive-data/data/airq.db-wal", True), ("edge/drive-data/data/photos/a.jpg", True), ("edge/drive-data/data/key.pem", True),
    ("drive-data/data/photos/a.jpg", True), ("drive-data/airq.db", True), ("backend/drive-data/data/photos/a.jpg", True), ("key.pem", True), ("backend/airq_2027-01-01.db", True),
    ("edge/drive-data/readings.csv", True), ("edge/drive-data/report.py", False),
])
def test_git_never_takes_tracks_photos_or_keys(path, ignored):
    done = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=REPO)
    if done.returncode > 1:
        pytest.skip("not a git checkout")
    assert (done.returncode == 0) is ignored
