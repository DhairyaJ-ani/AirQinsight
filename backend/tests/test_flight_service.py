"""The drone agent's flight checks: nothing may count as checked when it was not."""

import pytest

from app.services import flight_service
from ml_engine.report import flightplan

CALM = (3.0, 270.0)


def _plan(zone="green", battery=60):
    return {"airspace": {"zone": zone}, "battery": {"remaining_pct": battery}, "relocation": None}


def test_missing_inputs_are_not_checked_and_bad_ones_fail():
    assert flight_service.checks([], None, None) == dict.fromkeys(("vlos_ok", "airspace_ok", "battery_ok", "weather_ok"))
    bad = flight_service.checks([_plan("yellow", 10)], 12.0, {"latest": {"class": "dense"}})
    assert not any(bad.values())
    assert all(flight_service.checks([_plan()], 5.0, {"latest": {"class": "light"}}).values())


def test_target_is_a_dirty_place_far_from_stations():
    target = flight_service.best_target()
    assert target["km"] > flight_service.VERIFY_KM and target["above"] / target["days"] >= 0.65
    assert not flight_service.in_red_zone(target)


@pytest.mark.parametrize(("lat", "lon", "wind", "status"), [
    (19.09, 72.86, CALM, "no_go"),  # beside the airport: Central Government only
    (19.057, 73.102, CALM, "permission"),  # 5-8 km from an airport's edge
    (19.09, 72.86, (15.0, 270.0), "no_go"),
    (19.30, 72.99, CALM, "check_visibility"),
    (19.30, 72.99, None, "not_checked"),
])
def test_status(monkeypatch, lat, lon, wind, status):
    monkeypatch.setattr(flight_service, "wind_now", lambda *_: wind)
    out = flight_service.check_flight(lat, lon, "x")
    assert out["status"] == status and out["vlos_ok"] is None
    assert (out["battery_ok"] is None) == (wind is None)


@pytest.mark.asyncio
async def test_the_drone_page_gets_real_targets_and_legal_routes(auth_client):
    out = (await auth_client.get("/api/v1/drone/targets")).json()
    assert out["targets"] and not flightplan._airspace(flightplan.HOME, flightplan.HOME)["zone"] == "red"
    same_day = flight_service.day_targets(out["date"], flight_service.MUMBAI)["targets"]
    assert [t["name"] for t in out["targets"]] == [t["near"] for t in same_day]
    for t in out["targets"]:
        assert flightplan._airspace((t["launch"]["lat"], t["launch"]["lng"]), (t["lat"], t["lng"]))["zone"] != "red"
    first = (await auth_client.get("/api/v1/drone/target")).json()
    assert first["name"] == out["targets"][0]["name"]
