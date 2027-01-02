"""Test suite for AirQ Insight v2.0 multi-pollutant additions.

Covers:
1. Pollutant registry configuration
2. Compliance engine calculations
3. The endpoint that lists the pollutants
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from ml_engine.pollutant_config import get_pollutant, list_pollutants
from ml_engine.compliance import assess_point

client = TestClient(app)


def test_pollutant_registry():
    items = list_pollutants()
    keys = [p["key"] for p in items]
    assert "no2" in keys
    assert "pm25" in keys
    assert "pm10" in keys
    assert "so2" in keys
    assert "co" in keys
    assert "o3" in keys

    pm25 = get_pollutant("pm25")
    assert pm25.naaqs_annual == 40.0
    assert pm25.naaqs_24h == 60.0
    assert pm25.openaq_parameter_id == 2


def test_compliance_engine():
    # Compliant check
    res_clean = assess_point("pm25", 25.0)
    assert res_clean.naaqs_status == "compliant"
    assert res_clean.naaqs_exceedance_fraction < 0

    # Exceeded check
    res_dirty = assess_point("pm25", 65.0)
    assert res_dirty.naaqs_status == "exceeded"
    assert res_dirty.naaqs_exceedance_fraction > 0
    assert res_dirty.naaqs_threshold == 40.0


def test_api_list_pollutants():
    res = client.get("/api/v1/pollutants/")
    assert res.status_code == 200
    data = res.json()
    keys = [p["key"] for p in data]
    assert "pm25" in keys
    assert "no2" in keys


def test_the_copied_ensemble_is_gone():
    """It returned one prediction three times as if three models agreed."""
    assert client.get("/api/v1/pollutants/mumbai/ensemble/pm25").status_code == 404


def test_unsupported_pollutant_handling():
    from ml_engine.training.train_pollutant import prepare_pollutant_dataset
    with pytest.raises(ValueError, match="insufficient_data"):
        prepare_pollutant_dataset("data/namp_openaq_all_pollutants.csv", "co")

    with pytest.raises(ValueError, match="Unsupported pollutant"):
        prepare_pollutant_dataset("data/namp_openaq_all_pollutants.csv", "unknown_gas")

