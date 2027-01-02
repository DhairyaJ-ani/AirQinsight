"""Uploaded street readings replace the map's estimate at their spot, on a day that has a map."""
import pytest

from app.dependencies import get_current_user
from app.main import app
from app.services import site_evidence, street_readings

DAY = "2025-11-23"
SPOT = (19.0270, 72.8380)  # Shivaji Park: no CPCB station within 300 m


@pytest.fixture(autouse=True)
def folder(monkeypatch, tmp_path):
    monkeypatch.setenv("STREET_DATA_DIR", str(tmp_path))
    return tmp_path


def _csv(hours, value=100, day=DAY, at=SPOT, name="School gate"):
    return ("time,lat,lon,no2,name\n" + "".join(f"{day} {h:02d}:15,{at[0]},{at[1]},{value},{name}\n" for h in hours)).encode()


def test_a_full_day_replaces_the_estimate():
    before = site_evidence.limit_check(*SPOT, DAY, 41)
    assert not before["station"] or not before["station"].get("uploaded")
    out = street_readings.save(_csv(range(24)))
    assert out["days"][0]["spots"][0]["value"] == 100 and out["left_out"] == 0
    after = site_evidence.limit_check(*SPOT, DAY, 41)
    assert after["status"] == "over" and after["station"]["value"] == 100 and after["station"]["km"] <= site_evidence.AT_STATION_KM
    assert "41" not in after["text"] and "not from an official station" in after["text"]
    assert site_evidence.limit_check(*SPOT, "2025-11-24", 41) == site_evidence._station_check(*SPOT, "2025-11-24", 41)  # other days stay
    assert site_evidence.limit_check(19.06, 72.90, DAY, 41) == site_evidence._station_check(19.06, 72.90, DAY, 41)  # other places stay


def test_a_few_hours_are_shown_but_do_not_decide_the_limit():
    street_readings.save(_csv([9, 10], 30))
    out = site_evidence.limit_check(*SPOT, DAY, 41)
    assert out["station"]["value"] == 30 and "over 2 hours" in out["text"] and "too short" in out["text"]
    assert out["status"] == site_evidence._station_check(*SPOT, DAY, 41)["status"]


def test_an_official_station_at_the_spot_stays_first():
    from ml_engine.report.station_hours import readings_of

    byculla = next(r for r in readings_of(DAY) if r["station"] == "Byculla")
    at = byculla["lat"], byculla["lon"]
    street_readings.save(_csv(range(24), 5, at=at))
    assert site_evidence.limit_check(*at, DAY, 41)["station"]["value"] == byculla["value"]


def test_a_second_upload_corrects_the_first_and_remove_clears_it():
    street_readings.save(_csv(range(12), 50))
    street_readings.save(_csv(range(6, 18), 90))
    spot, = street_readings.readings_of(DAY)
    assert spot["hours"] == 18 and spot["by_hour"][0] == 50 and spot["by_hour"][6] == 90
    assert street_readings.remove(DAY) and street_readings.readings_of(DAY) == [] and not street_readings.remove(DAY)


@pytest.mark.parametrize("content, said", [
    (b"\x00\xff\xfe", "CSV"), (b"", "CSV"), (b"time,lat,lon,percent\n", "no2"), (_csv([9], day="2024-05-01"), "no map"),
    (_csv([9], 900), "No usable"), (_csv([9], "nan"), "No usable"), (_csv([9], at=(28.6, 77.2)), "No usable"),
    (f"time,lat,lon,no2\n{DAY},19.027,72.838,40\n".encode(), "No usable")])  # a date without a clock time is not midnight
def test_bad_files_are_refused_with_a_reason(content, said, folder):
    with pytest.raises(ValueError, match=said):
        street_readings.save(content)
    assert not list(folder.iterdir())


def test_markup_in_a_name_is_removed():
    street_readings.save(_csv([9], name="<img src=x onerror=alert(1)>"))
    assert not set("<>=") & set(street_readings.readings_of(DAY)[0]["station"])


@pytest.mark.asyncio
async def test_only_an_operator_may_upload_but_everyone_sees_it(admin_client, client):
    sent = await admin_client.post("/api/v1/evidence/street", files={"file": ("a.csv", _csv(range(24)), "text/csv")})
    assert sent.status_code == 200
    circles = (await client.get("/api/v1/evidence/readings", params={"date": DAY})).json()
    assert [c["value"] for c in circles if c.get("uploaded")] == [100] and len(circles) > 15
    app.dependency_overrides.clear()
    for call in (client.post("/api/v1/evidence/street", files={"file": ("a.csv", b"", "text/csv")}), client.delete("/api/v1/evidence/street", params={"date": DAY})):
        assert (await call).status_code == 401
    app.dependency_overrides[get_current_user] = lambda: {"id": "u", "role": "NORMAL_USER"}
    assert (await client.post("/api/v1/evidence/street", files={"file": ("a.csv", b"", "text/csv")})).status_code == 403
    app.dependency_overrides[get_current_user] = lambda: {"id": "a", "role": "ADMIN"}
    assert (await client.delete("/api/v1/evidence/street", params={"date": "../x"})).status_code == 422
    assert street_readings.readings_of(DAY)


BOX = (72.81, 19.0, 72.87, 19.05)


@pytest.mark.parametrize("language", ["en", "hi", "mr"])
def test_chat_case_file_and_pdf_texts_name_the_reading(language):
    from app.agent import places
    from app.agent.translations import translate
    from app.services import case_service
    from ml_engine.report import audience, texts

    box = tuple(map(float, places.area("Andheri")["bbox"].split(",")))
    facts = {"date": DAY, "area": {"bbox": box}, "current": {"status": "normal"}}
    assert street_readings.text(DAY, box) == "" and not any("School gate" in line for line in places.day_lines("Andheri", DAY, language))
    street_readings.save(_csv(range(24), at=places.PLACES["Andheri"][:2]))
    assert "School gate 100 µg/m³ (24 h)" in texts.measured_text(facts, language) and "School gate" in audience._street(facts, language)
    assert texts.shown_status(facts) == "elevated"
    assert translate(street_readings.text(DAY, box, between="\n"), language) == street_readings.text(DAY, box, language, "\n")
    assert any("School gate" in line for line in places.day_lines("Andheri", DAY, language))
    assert any("School gate" in line for line in case_service.brief("Andheri", DAY, language)["lines"])
    assert street_readings.text(DAY, (72.9, 19.0, 73.0, 19.05)) == ""  # another area


def test_a_short_reading_is_never_called_above_the_limit():
    street_readings.save(_csv([9], 200))
    assert "(1 h)" in street_readings.text(DAY, BOX) and "Above" not in street_readings.text(DAY, BOX)


def test_the_map_picture_changes_with_an_upload():
    from app.services.map_picture import map_png

    before = map_png(DAY, *SPOT)
    street_readings.save(_csv(range(24)))
    after = map_png(DAY, *SPOT)
    street_readings.remove(DAY)
    assert before and after != before and map_png(DAY, *SPOT) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("question", ["Show me the NO2 map of Dadar on 23 November 2025", "Is the air in Dadar above the limit on 23 November 2025?"])
async def test_the_chat_answer_has_the_reading(question):
    from app.agent.graph import run_agent

    street_readings.save(_csv(range(24)))
    out = await run_agent(question, f"street-{len(question)}")
    assert "School gate 100 µg/m³ (24 h)" in str(out["response"]) + str(out.get("mission_cards"))


def test_a_spot_whose_name_is_a_number_can_be_read_out():
    street_readings.save(_csv(range(14), 120, name="101"))
    assert "Above India's 24-hour limit of 80 at: 101" in street_readings.text(DAY, (72.8, 19.0, 72.9, 19.1))


def test_a_date_cannot_point_outside_the_folder(folder):
    from fastapi.testclient import TestClient

    (folder / "inner").mkdir()
    (folder / "private.csv").write_text("lat,lon\n19,72\n")
    assert street_readings.readings_of("inner/../private") == []
    reply = TestClient(app, raise_server_exceptions=False).get("/api/v1/evidence/map", params={"date": "inner/../private"})
    assert reply.status_code == 404
