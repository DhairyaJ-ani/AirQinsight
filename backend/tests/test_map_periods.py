"""Nov-Dec 2025 and Nov-Dec 2026 are both on the map; adding 2026 left 2025 as it was."""
import pytest

from app.api.v1.historical.router import BUNDLED_DATASETS, _list_available_dates
from app.services import upload_data


@pytest.mark.parametrize("pollutant", ["no2", "pm25", "pm10", "so2", "o3", "co"])
def test_both_periods_are_available(pollutant):
    dates = upload_data.available_dates(pollutant)
    assert sum(d.startswith("2025") for d in dates) == 61 and sum(d.startswith("2026") for d in dates) == 50
    assert upload_data.default_date(pollutant).startswith("2026")
    for date in ("2025-11-05", "2026-12-19"):
        assert upload_data.read_day(date, pollutant)[2] == date  # that day's own file, not a stand-in
        listed = next(ds for ds in BUNDLED_DATASETS if ds["id"] == upload_data.dataset_id(pollutant, date))
        assert date in _list_available_dates(listed)


def test_each_period_has_its_own_model_run():
    old, new = upload_data.period_dir("2025-11-05"), upload_data.period_dir("2026-12-19")
    assert old != new and len(list(old.glob("*.tif"))) == 61 and len(list(new.glob("*.tif"))) == 50
