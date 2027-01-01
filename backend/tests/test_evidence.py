"""The accuracy page, the downloads and the questions the chatbot used to miss."""
import io

import pytest
import rasterio

from app.agent.parser import parse_intent


@pytest.mark.asyncio
async def test_scores_and_downloads(auth_client):
    data = (await auth_client.get("/api/v1/evidence/accuracy")).json()
    assert [s["above_limit_found"] for s in data["scores"]] == [0, 0]  # change the advice in the chat when this improves
    csv = (await auth_client.get("/api/v1/evidence/csv")).text.splitlines()
    assert len(csv) - 1 == sum(s["station_days"] for s in data["scores"])
    with rasterio.open(io.BytesIO((await auth_client.get("/api/v1/evidence/geotiff?date=2026-12-19")).content)) as tif:
        assert tif.count == 2 and tif.bounds.left < 72.88 < tif.bounds.right and "Copernicus" in tif.tags()["citation"]
    assert (await auth_client.get("/api/v1/evidence/geotiff?date=2024-01-01")).status_code == 404


@pytest.mark.parametrize(("question", "says"), [
    ("What is the uncertainty of the NO2 map and how was it validated?", "0 of 50"),
    ("Can I trust differences between neighbourhoods?", "**not** reliable"),
    ("Which published papers is this method based on?", "no published paper"),
    ("Give me a CSV with sources and citations", "/api/v1/evidence/csv"),
    ("I am a ward officer in Mumbai, which places should we inspect first?", "Andheri East"),
    ("My father has COPD, is it safe for him to go out?", "PM2.5"),
    ("I have asthma, should I go outside today in Mumbai?", "108"),
    ("क्या बच्चों को बाहर खेलना चाहिए?", "108"),
])
@pytest.mark.asyncio
async def test_questions_of_each_stakeholder(question, says):
    assert says in str(await parse_intent({"user_query": question}))


@pytest.mark.asyncio
async def test_every_station_has_its_record_of_high_days(auth_client):
    from ml_engine.report import accuracy

    rows = (await auth_client.get("/api/v1/evidence/stations")).json()
    scores = {s["period"]: s for s in (await auth_client.get("/api/v1/evidence/accuracy")).json()["scores"]}
    for period, s in scores.items():
        mine = [r for r in rows if r["period"] == period]
        enough = accuracy.pairs()[lambda p: p["period"] == period].groupby("station").size() >= accuracy.MIN_DAYS
        assert (len(mine), sum(r["days_above"] for r in mine)) == (enough.sum(), s["above_limit"])


def test_days_with_a_stuck_sensor_are_left_out(tmp_path):
    from ml_engine.report import station_check

    days = [f"2026-11-{d:02d}" for d in range(1, 8)]
    f = tmp_path / "d.csv"
    f.write_text("sensor_id,date,no2\n" + "".join(f"1,{d},7.6\n2,{d},{20 + i}\n" for i, d in enumerate(days)) + "1,2026-11-08,9\n3,2026-11-08,9\n")
    left = station_check.readings(f)
    assert left["sensor_id"].tolist() == [1] + [2] * 7 + [3]


@pytest.mark.asyncio
async def test_the_map_and_the_panel_show_what_the_stations_measured(auth_client):
    from app.services.site_evidence import limit_check

    day = {r["station"]: r for r in (await auth_client.get("/api/v1/evidence/readings", params={"date": "2025-11-23"})).json()}
    assert day["Byculla"]["value"] == 96 and len(day) > 15
    pm = (await auth_client.get("/api/v1/evidence/readings", params={"date": "2025-11-23", "pollutant": "pm25"})).json()
    assert pm and {r["station"]: r["value"] for r in pm} != {k: r["value"] for k, r in day.items()}
    assert (await auth_client.get("/api/v1/evidence/readings", params={"date": "2024-01-01"})).json() == []
    station = limit_check(day["Byculla"]["lat"], day["Byculla"]["lon"], "2025-11-23", 41)["station"]
    hours = [h for h in station["hours"] if h is not None]
    assert len(station["hours"]) == 24 and abs(sum(hours) / len(hours) - 96) < 3
    assert station["days"][-1] == ["2025-11-23", 96] and len(station["days"]) == 14
