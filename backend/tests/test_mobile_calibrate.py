"""The mobile unit beside a CPCB station, on made-up data: what passes, what fails and what is never written."""

import json

import numpy as np
import pandas as pd
import pytest

from ml_engine.mobile import calibrate


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(calibrate, "DRIVES", tmp_path)
    monkeypatch.setattr(calibrate, "CALIBRATION", tmp_path / "calibration.json")
    return tmp_path / "calibration.json"


def shared(days=6, follows=True):
    rng = np.random.default_rng(1)
    hours = pd.date_range("2027-01-03", periods=days * 24, freq="h")
    temp = 27 + 4 * np.sin(2 * np.pi * (hours.hour - 9) / 24) + rng.normal(0, 0.3, len(hours))
    rh = 60 - 2 * (temp - 27) + rng.normal(0, 3, len(hours))
    no2 = 50 - 4 * (temp - 27) + rng.normal(0, 12 if follows else 3, len(hours))
    volts = 1 + (0.004 * no2 + 0.01 * (temp - 27) if follows else 0) + rng.normal(0, 0.01, len(hours))
    return pd.DataFrame({"no2_v": volts, "temp_c": temp, "rh_pct": rh, "no2": no2}, index=hours)


def raw(hours, minutes=60):
    """One reading a minute of these hours, as the unit writes them."""
    d = hours.loc[hours.index.repeat(minutes)]
    when = d.index + pd.to_timedelta(np.tile(np.arange(minutes), len(hours)), unit="min")
    wobble = 1e-4 * (np.arange(len(d)) % 2)  # a real voltage is never exactly the same for a minute
    return d[calibrate.INPUTS].assign(no2_v=d["no2_v"] + wobble, time=when.strftime("%Y-%m-%dT%H:%M:%S.000+05:30"), lat=19.0, lon=72.86).reset_index(drop=True)


def run(tmp_path, monkeypatch, d, end):
    raw(d).to_csv(tmp_path / "2027-01-03_raw.csv", index=False)
    monkeypatch.setattr(calibrate, "station_hours", lambda *_: d["no2"])
    return calibrate.main(["12238591", "2027-01-03T00:00", end])


def test_a_stuck_voltage_does_not_make_an_hour():
    d = raw(shared(1))
    d.loc[d["time"].str[11:13] == "05", "no2_v"] = 1.2
    assert 5 not in calibrate.unit_hours(d, "2027-01-03T00:00", "2027-01-03").index.hour


def test_a_unit_that_follows_the_station_passes(tmp_path, monkeypatch, capsys, store):
    run(tmp_path, monkeypatch, shared(), "2027-01-08")
    assert "RESULT: passed" in capsys.readouterr().out
    cal = calibrate.load()
    assert cal["passed"] is True and cal["sensor_id"] == 12238591 and cal["b"] > 0
    assert cal["fit_days"] == ["2027-01-03", "2027-01-06"] and cal["hidden_days"] == ["2027-01-07", "2027-01-08"]


def test_noise_that_only_temperature_explains_fails(tmp_path, monkeypatch, capsys, store):
    store.write_text("older")
    d = shared(follows=False)
    r = calibrate.check(d)
    assert r["result"] == "failed" and r["rules"] == {"better than the average": True, "better than without no2_v": False, "follows the station": True}
    run(tmp_path, monkeypatch, d, "2027-01-08")
    out = capsys.readouterr().out
    assert "RESULT: failed" in out and "no longer used" in out
    assert calibrate.load() is None and not store.exists() and (tmp_path / "calibration_withdrawn.json").read_text() == "older"


def test_too_few_hidden_hours_is_not_a_pass(tmp_path, monkeypatch, capsys, store):
    d = shared()
    d = d[(d.index < "2027-01-07") | (d.index.hour < 14)]  # the last two days have 28 hours
    r = calibrate.check(d)
    assert r["hidden_hours"] == 28 and all(r["rules"].values()) and r["result"] == "not enough data"
    run(tmp_path, monkeypatch, d, "2027-01-08")
    assert "RESULT: not enough data" in capsys.readouterr().out and not store.exists()
    assert calibrate.check(shared(1))["result"] == "not enough data"


@pytest.mark.parametrize("days", [2, 3])
def test_two_or_three_days_are_a_first_check(tmp_path, monkeypatch, capsys, store, days):
    run(tmp_path, monkeypatch, shared(days), f"2027-01-0{2 + days}")
    assert "RESULT: first check" in capsys.readouterr().out
    assert not store.exists() and calibrate.load() is None


def test_an_hour_needs_45_minutes_and_the_warm_up_is_left_out():
    d = shared(1)
    some = lambda hour, every: raw(d.iloc[[hour]]).assign(no2_v=lambda r: r["no2_v"] + 1e-6 * np.arange(60))[np.arange(60) % every > 0]  # noqa: E731
    parts = pd.concat([raw(d.iloc[[8]]), some(9, 3), some(10, 4), raw(d.iloc[[11]])])  # 40 and 45 of the 60 minutes
    parts = pd.concat([parts, parts[parts["time"].str.contains("T09")]])  # more readings in the same 40 minutes
    got = calibrate.unit_hours(parts, "2027-01-03T08:30", "2027-01-03")
    assert list(got.index.hour) == [10, 11]
    assert got["no2_v"].iloc[0] == pytest.approx(d["no2_v"].iloc[10], abs=1e-4)


def test_a_restart_during_the_run_warms_up_again():
    d = raw(shared(1))
    d = d[~d["time"].str.contains("T05:[0-2]")]  # off for 30 minutes, back at 05:30
    assert set(range(24)) - set(calibrate.unit_hours(d, "2027-01-03T01:00", "2027-01-03").index.hour) == {0, 5}
    d = raw(shared(1))
    d = d[~d["time"].str.contains("T05:[345]")]  # back at 06:00, warm at 06:25
    assert 6 not in calibrate.unit_hours(d, "2027-01-03T01:00", "2027-01-03").index.hour


def test_hidden_days_never_change_the_fit():
    d = shared()
    other = d.copy()
    other.iloc[-48:] = other.iloc[-48:] * 3 + 7
    a, b = calibrate.check(d), calibrate.check(other)
    assert [a[k] for k in ("a", "b", "c", "d", "ranges")] == [b[k] for k in ("a", "b", "c", "d", "ranges")] and a["rmse"] != b["rmse"]


def test_no_value_outside_the_calibrated_range():
    cal = {"a": 0, "b": 50, "c": 0, "d": 0, "ranges": {"no2_v": [1, 2], "temp_c": [20, 30], "rh_pct": [40, 70], "no2": [55, 120]}}
    d = pd.DataFrame({"no2_v": [1.5, 2.1, 1.5, 1.5, 1.0, np.nan], "temp_c": [25, 25, 31, 25, 25, 25], "rh_pct": [50, 50, 50, 30, 50, 50]})
    got = calibrate.predict(cal, d)
    assert got[0] == 75 and got[1:].isna().all()


def test_station_hours_lose_stuck_zero_and_impossible_values():
    h = pd.DataFrame({"date": [f"2027-01-03 {i:02d}:00" for i in range(10)] + ["2027-01-03 09:00"], "no2": [30, 0, 501, 31, 38, 38, 38, 38, 38, 40, 41]})
    assert calibrate.clean_station(h).tolist() == [30, 31, 40]


@pytest.mark.parametrize("args, message", [
    (["12243927", "2027-01-03T20:00", "2027-01-09"], "Sion, Mumbai - MPCB cannot be used: its NO2 sensor looks stuck"),
    (["1", "2027-01-03T20:00", "2027-01-09"], "is not in"),
    (["12238591", "2027-01-03", "2027-01-09"], "START must look like"),
    (["12238591", "2027-01-10T20:00", "2027-01-09"], "START is after END"),
])
def test_bad_arguments_are_refused(capsys, args, message):
    with pytest.raises(SystemExit):
        calibrate.main(args)
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("text", ["", "[]", "{}", json.dumps({"passed": False}), json.dumps({"passed": True, "a": 1})])
def test_a_broken_or_failed_file_is_no_calibration(store, text):
    store.write_text(text)
    assert calibrate.load() is None
