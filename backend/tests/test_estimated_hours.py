"""Missing station hours are estimated only between two readings, and never counted as measured."""
import numpy as np
import pytest

from ml_engine.report import station_hours


@pytest.fixture
def hours(monkeypatch):
    v = np.full((1, 3, 24), np.nan)
    monkeypatch.setattr(station_hours, "_store", lambda: ([7], ["2026-12-01", "2026-12-02", "2026-12-04"], {"no2": v}))
    return v[0]


def test_a_gap_lies_on_the_line_between_its_neighbours(hours):
    hours[1, [5, 8]] = 20, 50
    assert station_hours.estimated_hours(7, "2026-12-02") == [{"hour": 6, "value": 30, "error": 7}, {"hour": 7, "value": 40, "error": 7}]
    shown = station_hours.trend(7, "2026-12-02")
    assert shown["hours"][6] is None and len(shown["estimated"]) == 2


def test_a_gap_over_midnight_uses_the_day_before(hours):
    hours[0, 23], hours[1, 1] = 10, 30
    assert station_hours.estimated_hours(7, "2026-12-02") == [{"hour": 0, "value": 20, "error": 6}]


def test_long_gaps_and_open_ends_stay_empty(hours):
    hours[1, [5, 10]] = 20, 50  # four hours missing
    hours[1, 23], hours[2, 1] = 40, 60  # 2 December and 4 December are not neighbours
    assert station_hours.estimated_hours(7, "2026-12-02") == [] and station_hours.estimated_hours(7, "2026-12-04") == []
    assert station_hours.estimated_hours(7, "2026-12-09") == []
