"""The mobile unit's road sections on the map: made-up files, no real drive."""
import pytest

from app.services import drive_sections

URL = "/api/v1/evidence/drive"
HEADER = "lat,lon,pct_vs_trip,pct_vs_trip_adjusted,readings,trips"


@pytest.fixture
def drives(tmp_path, monkeypatch):
    monkeypatch.setattr(drive_sections, "DRIVES", tmp_path)
    monkeypatch.setattr(drive_sections.calibrate, "load", lambda: None)
    return tmp_path


@pytest.mark.parametrize("date", ["../../.env", "2027-02-30", "2027-1-1", "20270101", "2027-01-01/../x", ""])
@pytest.mark.asyncio
async def test_a_wrong_date_is_refused(auth_client, drives, date):
    assert (await auth_client.get(URL, params={"date": date})).status_code == 422


@pytest.mark.asyncio
async def test_sections_are_sent_and_never_the_raw_track(auth_client, drives):
    (drives / "2027-01-01_raw.csv").write_text("lat,lon\n19.0,72.8\n")
    assert (await auth_client.get(URL, params={"date": "2027-01-01"})).json() == []
    (drives / "2027-01-01_sections.csv").write_text(f"{HEADER}\n19.0512,72.8741,3.94,,21,3\n19.06,72.88,,1.0,5,1\n")
    assert (await auth_client.get(URL, params={"date": "2027-01-01"})).json() == [
        {"lat": 19.0512, "lon": 72.8741, "value": 3.9, "unit": "% vs trip", "calibrated": False, "error": None, "readings": 21, "trips": 3}]


@pytest.mark.asyncio
async def test_ugm3_only_with_a_passed_calibration(auth_client, drives, monkeypatch):
    path = drives / "2027-01-01_sections.csv"
    path.write_text(f"{HEADER},no2_ugm3\n19.05,72.87,3.94,2.0,21,3,61.26\n")
    row = (await auth_client.get(URL, params={"date": "2027-01-01"})).json()[0]
    assert (row["value"], row["unit"], row["calibrated"], row["error"]) == (3.9, "% vs trip", False, None)

    monkeypatch.setattr(drive_sections.calibrate, "load", lambda: {"rmse": 12.4567})
    row = (await auth_client.get(URL, params={"date": "2027-01-01"})).json()[0]
    assert (row["value"], row["unit"], row["calibrated"], row["error"]) == (61.3, "µg/m³", True, 12.5)

    path.write_text(f"{HEADER}\n19.05,72.87,3.94,2.0,21,3\n")  # passed, but this drive was not converted
    row = (await auth_client.get(URL, params={"date": "2027-01-01"})).json()[0]
    assert (row["unit"], row["calibrated"]) == ("% vs trip", False)
