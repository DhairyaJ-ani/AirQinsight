from ml_engine.report import station_check, texts
from ml_engine.report.flightplan import plans_for

NEAR = {"near": "Airport", "lat": 19.10, "lon": 72.874, "value": 120.0}
FAR = {"near": "Uran", "lat": 18.88, "lon": 72.95, "value": 130.0}


def test_a_drone_flies_only_where_no_station_is_near(monkeypatch):
    monkeypatch.setattr(station_check, "offline", lambda: False)
    monkeypatch.setattr(station_check, "_day_mean", lambda sensor, date: 84.3)
    facts = {"date": "2025-11-23", "anomalies": [NEAR, FAR], "forecast": {}}
    plans = plans_for(facts)
    assert [p["target"]["near"] for p in plans] == ["Uran"]
    (check,) = facts["station_checks"]
    assert check["km"] <= station_check.VERIFY_KM and check["reading"] == 84.3
    for lang in ("en", "hi", "mr"):
        (line,) = texts.station_check_lines(facts, lang)
        assert "Airport" in line and "84 µg/m³" in line and "120" in line


def test_the_check_stands_without_a_reading(monkeypatch):
    def down(*_):
        raise OSError("down")

    monkeypatch.setattr(station_check, "offline", lambda: False)
    monkeypatch.setattr(station_check, "_day_mean", down)
    drone, checks = station_check.split([NEAR], "2026-05-10")  # not among the stored days
    assert drone == [] and checks[0]["reading"] is None
    assert "could not be loaded" in texts.station_check_lines({"station_checks": checks}, "en")[0]
