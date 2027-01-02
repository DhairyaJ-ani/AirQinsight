"""The mobile unit's cleaning and chance test, on small made-up data."""
import numpy as np
import pandas as pd
import pytest

from ml_engine.mobile.drive import chance, clean, main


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
