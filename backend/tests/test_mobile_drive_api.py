"""The mobile unit's road sections on the map: made-up files, no real drive."""
import numpy as np
import pytest
import xarray as xr

from app.services import drive_sections

URL = "/api/v1/evidence/drive"
HEADER = "lat,lon,pct_vs_trip,pct_vs_trip_adjusted,readings,trips"


@pytest.fixture
def drives(tmp_path, monkeypatch):
    monkeypatch.setattr(drive_sections, "DRIVES", tmp_path)
    return tmp_path


@pytest.mark.parametrize("date", ["../../.env", "2027-02-30", "2027-1-1", "20270101", "2027-01-01/../x", ""])
@pytest.mark.asyncio
async def test_a_wrong_date_is_refused(auth_client, drives, date):
    assert (await auth_client.get(URL, params={"date": date})).status_code == 422


@pytest.mark.asyncio
async def test_sections_are_sent_and_never_the_raw_track(auth_client, drives):
    (drives / "2027-01-01_raw.csv").write_text("lat,lon\n19.0,72.8\n")
    assert (await auth_client.get(URL, params={"date": "2027-01-01"})).json() == []
    (drives / "2027-01-01_sections.csv").write_text(f"{HEADER}\n19.0512,72.8741,1.2,3.94,21,3\n19.06,72.88,1.0,,5,1\n")
    assert (await auth_client.get(URL, params={"date": "2027-01-01"})).json() == [
        {"lat": 19.0512, "lon": 72.8741, "value": 3.9, "unit": "% vs trip", "calibrated": False, "error": None, "readings": 21, "trips": 3}]


@pytest.mark.asyncio
async def test_ugm3_only_with_its_error(auth_client, drives):
    path = drives / "2027-01-01_sections.csv"
    for text, shown in [
        (f"{HEADER},no2_ugm3\n19.05,72.87,2.0,3.94,21,3,61.26\n", (3.9, "% vs trip", False, None)),  # no error, so not from a passed calibration
        (f"{HEADER},no2_ugm3,error_ugm3\n19.05,72.87,2.0,3.94,21,3,61.26,12.5\n", (61.3, "µg/m³", True, 12.5)),
        (f"{HEADER},no2_ugm3,error_ugm3\n19.05,72.87,2.0,3.94,21,3,,12.5\n", (3.9, "% vs trip", False, None)),  # outside the calibrated range
    ]:
        path.write_text(text)
        row = (await auth_client.get(URL, params={"date": "2027-01-01"})).json()[0]
        assert (row["value"], row["unit"], row["calibrated"], row["error"]) == shown


@pytest.mark.asyncio
async def test_the_days_with_a_drive_are_named(auth_client, drives):
    (drives / "2027-01-01_raw.csv").write_text("x")
    (drives / "2027-01-03_sections.csv").write_text(HEADER)
    assert (await auth_client.get(f"{URL}/days")).json() == ["2027-01-03"]


@pytest.fixture
def our_map(monkeypatch):
    """Ten cells of 0.0025 degrees along one road; the map rises to the middle and falls again."""
    from app.services import map_picture, upload_data

    values = np.array([[30, 33, 36, 41, 48, 47, 40, 37, 32, 31.0]])
    day = xr.Dataset({"no2_surface": (("y", "x"), values)}, {"y": [19.05], "x": 72.87 + 0.0025 * np.arange(10)})
    monkeypatch.setattr(map_picture, "_fine_axes", lambda date: (None, None))
    monkeypatch.setattr(upload_data, "_run_day", lambda *a: day)
    monkeypatch.setattr(upload_data, "available_dates", lambda: ["2027-01-01"])
    return values[0]


def _drive(path, values, cells=None):
    rows = [f"19.05,{72.87 + 0.0025 * c + off:.5f},0,{v},20,3" for c, v in zip(cells or range(len(values)), values) for off in (-0.0005, 0.0005)]
    (path / "2027-01-01_sections.csv").write_text("\n".join([HEADER, *rows]))


@pytest.mark.asyncio
async def test_a_drive_is_compared_with_the_map_cell_by_cell(auth_client, drives, our_map):
    _drive(drives, (our_map - 37) / 4)
    r = (await auth_client.get(f"{URL}/check", params={"date": "2027-01-01"})).json()
    assert r["cells"] == 10 and len(r["map"]) == 20 and r["correlation"] == 1.0 and r["by_chance"] == 0.1 and r["difference"] is None
    assert "µg/m³" not in r["text"] and "can be chance" in r["text"]  # ten cells cannot prove more


@pytest.mark.asyncio
async def test_a_short_or_missing_drive_gives_no_match(auth_client, drives, our_map):
    assert (await auth_client.get(f"{URL}/check", params={"date": "2027-01-01"})).json()["text"] == ""
    _drive(drives, [1, 2, 3])
    r = (await auth_client.get(f"{URL}/check", params={"date": "2027-01-01"})).json()
    assert r["correlation"] is None and "too few" in r["text"]


def test_a_calibrated_drive_shows_the_difference_in_ugm3(drives, our_map):
    rows = [f"19.05,{72.87 + 0.0025 * c:.4f},0,0,20,3,{v + 12},9" for c, v in enumerate(our_map)]
    (drives / "2027-01-01_sections.csv").write_text("\n".join([HEADER + ",no2_ugm3,error_ugm3", *rows]))
    r = drive_sections.cross_check("2027-01-01")
    assert r["difference"] == 12.0 and "12 µg/m³ more than the map" in r["text"]
