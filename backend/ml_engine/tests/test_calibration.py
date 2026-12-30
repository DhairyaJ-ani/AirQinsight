import json

import numpy as np
import pandas as pd
import pytest

from ml_engine.calibration import calibration_for, evaluate, fit_factor


def test_only_the_calibrated_city_gets_a_factor():
    assert calibration_for((72.713, 18.743, 73.013, 19.443))["city"] == "mumbai"
    assert calibration_for((77.0, 28.4, 77.4, 28.8)) is None


def test_factor_ignores_one_odd_station_and_removes_the_offset_elsewhere():
    rng = np.random.default_rng(0)
    days = [*pd.date_range("2025-10-01", periods=20), *pd.date_range("2026-02-01", periods=20)]
    pairs = pd.DataFrame([{"station_id": s, "date": str(d.date()), "map": m, "no2": m * (0.05 if s == 0 else 0.7)}
                          for s in range(15) for d in days for m in [rng.uniform(20, 60)]])
    assert fit_factor(pairs) == pytest.approx(0.7)
    report = evaluate(pairs[pairs.station_id > 0])
    assert report["before"]["bias"] > 10 and abs(report["after"]["bias"]) < 0.1
    assert "2 periods" in report["design"]


def test_a_map_with_the_current_factor_is_used_before_older_ones(tmp_path, monkeypatch):
    from ml_engine import service

    box = (72.77, 18.88, 73.12, 19.32)
    for name, factor in {"a_none": None, "b_outdated": 0.5, "c_current": calibration_for(box)["factor"]}.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "report.json").write_text(json.dumps({
            "config": {"bbox": box, "start_date": "2025-11-01", "end_date": "2025-11-30"}, "ensemble_downscaler": {},
            "pretrained_surface_model": {"calibration": {"factor": factor}} if factor else {}}))
    monkeypatch.setattr(service, "RUNS_ROOT", tmp_path)
    assert service.cached_runs(box, pd.Timestamp("2025-11-20"))[0][0].name == "c_current"
