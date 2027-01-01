"""Attacks from the security review, replayed: each must be refused or harmless."""

import io
import time

import numpy as np
import pytest
import rasterio
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from rasterio.transform import from_origin

from app.agent import guard
from app.agent.docx_parser import parse_docx
from app.services import upload_data
from ml_engine.report import pdf

EVIL = {"Origin": "https://evil.example"}


def _tif(path=None) -> bytes:
    with rasterio.MemoryFile() as mem:
        with mem.open(driver="GTiff", width=4, height=4, count=1, dtype="float32", crs="EPSG:4326", transform=from_origin(72, 20, 1, 1)) as dst:
            dst.write(np.full((1, 4, 4), 7, "float32"))
        content = mem.read()
    if path:
        path.write_bytes(content)
    return content


def test_an_upload_cannot_make_the_server_open_other_files(tmp_path):
    _tif(tmp_path / "secret.tif")
    vrt = (f'<VRTDataset rasterXSize="4" rasterYSize="4"><VRTRasterBand dataType="Float32" band="1"><SimpleSource>'
           f'<SourceFilename>{tmp_path}/secret.tif</SourceFilename><SourceBand>1</SourceBand></SimpleSource></VRTRasterBand></VRTDataset>')
    with pytest.raises(ValueError, match="GeoTIFF"):
        upload_data.process(vrt.encode(), "a.tif")
    assert upload_data.process(_tif(), "a.tif")["raw"].shape == (4, 4)


def _form(fill) -> bytes:
    doc, out = Document(), io.BytesIO()
    fill(doc)
    doc.save(out)
    return out.getvalue()


def _wide_cell(doc):
    cell = doc.add_table(rows=1, cols=2).rows[0].cells[0]
    span = OxmlElement("w:gridSpan")
    span.set(qn("w:val"), "1000000")
    cell._tc.get_or_add_tcPr().append(span)


@pytest.mark.parametrize("fill", [
    _wide_cell,
    lambda d: d.add_paragraph("min lon 1 min lat 1 max lon 1 " * 300),
    lambda d: [d.add_paragraph("min lon 1 min lat 1 max lon 1 " * 30) for _ in range(300)],
    lambda d: d.add_paragraph("City: a" + "_ " * 80_000 + "b"),
])
def test_no_form_can_freeze_the_server(fill):
    content, start = _form(fill), time.perf_counter()
    parse_docx(content)
    assert time.perf_counter() - start < 2


def test_a_form_box_is_still_read():
    text = _form(lambda d: d.add_paragraph("Min Lon: 72.8 Min Lat: 19.0 Max Lon: 72.9 Max Lat: 19.1"))
    assert parse_docx(text)["bbox"] == "72.8,19.0,72.9,19.1"


@pytest.mark.parametrize("box", ["a,b,c,d", "1,2,3", "nan,nan,nan,nan", "73,19,72,20", "72,19,73,inf"])
def test_a_broken_box_is_dropped(box):
    assert "bbox" not in guard.clean({"bbox": box})


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ['x <img src="/etc/passwd"/>', '<a href="javascript:app.alert(1)">x</a>', "A <b>B", "मुंबई", " ", 'x";filename="evil.exe'])
async def test_names_are_plain_text_in_the_simulation_pdf(auth_client, name):
    r = await auth_client.post("/api/v1/simulator/report", json={
        "region_name": name, "scenario_name": name, "impact": {"baseline_compliance": name, "executive_summary": name}, "policy_changes": {name: 0.5}})
    assert r.status_code == 200 and b"/URI" not in r.content and b"/Annots" not in r.content  # no link of any kind
    assert r.headers["content-disposition"].count("filename=") == 1 and "evil.exe" not in r.headers["content-disposition"]


def test_a_place_name_keeps_no_markup():
    assert "<" not in pdf._name('x <img src="/a.png"/>') and pdf._name("Andheri East") == "Andheri East"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/api/v1/drone/calibrate_acc", "/api/v1/drone/calibrate_mag", "/api/v1/drone/haze", "/api/v1/agent/chat"])
async def test_another_site_cannot_change_anything(auth_client, monkeypatch, path):
    called = []
    monkeypatch.setattr("app.api.v1.drone.router.calibrate_drone_acc", lambda: called.append(1))
    monkeypatch.setattr("app.api.v1.drone.router.calibrate_drone_mag", lambda: called.append(1))
    assert (await auth_client.post(path, headers=EVIL)).status_code == 403
    assert (await auth_client.post(path, headers={"Origin": "null"})).status_code == 403
    assert not called


@pytest.mark.asyncio
async def test_our_own_page_still_works_and_foreign_host_names_do_not(admin_client, monkeypatch):
    monkeypatch.setattr("app.api.v1.drone.router.calibrate_drone_acc", lambda: True)
    ours = {"Origin": "http://localhost:3000"}
    assert (await admin_client.post("/api/v1/drone/calibrate_acc", headers=ours)).json() == {"success": True}
    assert (await admin_client.get("/health", headers={"Host": "evil.example:8000"})).status_code == 403
    assert (await admin_client.get("/health", headers={"Host": "192.168.1.20:8000"})).status_code == 200


def test_live_streams_refuse_another_site(monkeypatch):
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    from app.main import app

    monkeypatch.setattr("app.api.v1.drone.router.get_drone_attitude", lambda: {"roll": 1})
    with pytest.raises(WebSocketDisconnect):
        with TestClient(app).websocket_connect("/api/v1/drone/ws/attitude", headers=EVIL):
            pass
    with TestClient(app).websocket_connect("/api/v1/drone/ws/attitude", headers={"Origin": "http://localhost:3000"}) as ws:
        assert ws.receive_json() == {"roll": 1}


@pytest.mark.asyncio
async def test_downloads_and_drone_position_need_a_login(client, auth_client):
    assert (await auth_client.post("/api/v1/pollutants/openaq/fetch", json={})).status_code == 403  # admin only
    from app.main import app

    app.dependency_overrides.clear()
    for method, path in (("POST", "/api/v1/pollutants/openaq/fetch"), ("GET", "/api/v1/pollutants/openaq/mumbai/live"),
                         ("GET", "/api/v1/drone/telemetry"), ("POST", "/api/v1/drone/calibrate_acc")):
        assert (await client.request(method, path, json={})).status_code == 401


@pytest.mark.asyncio
async def test_model_files_are_not_served(client):
    assert (await client.get("/files/any/model.pkl")).status_code == 404


OPERATOR_ONLY = [("POST", "/api/v1/drone/calibrate_acc"), ("POST", "/api/v1/drone/calibrate_mag"), ("GET", "/api/v1/drone/telemetry"), ("POST", "/api/v1/drone/haze"),
                 ("GET", "/api/v1/pollutants/openaq/mumbai/live"), ("POST", "/api/v1/pollutants/openaq/fetch"), ("POST", "/api/v1/downscale/process")]


@pytest.mark.asyncio
@pytest.mark.parametrize("method,path", OPERATOR_ONLY)
async def test_powerful_actions_are_for_admins(auth_client, method, path):
    assert (await auth_client.request(method, path, files={"file": ("a.tif", _tif())} if "process" in path else None)).status_code == 403


@pytest.mark.asyncio
async def test_an_admin_can_upload(admin_client):
    assert (await admin_client.post("/api/v1/downscale/process", files={"file": ("a.tif", _tif())})).status_code == 200


@pytest.mark.asyncio
async def test_the_owner_at_this_computer_counts_as_operator_only_in_demo_mode(client, monkeypatch):
    from app.core.config import settings

    async def upload():
        return (await client.post("/api/v1/downscale/process", files={"file": ("a.tif", _tif())})).status_code

    assert await upload() == 401
    monkeypatch.setattr(settings, "LOCAL_DEMO_MODE", True)
    assert await upload() == 200
    assert (await client.post("/api/v1/pollutants/openaq/fetch", json={})).status_code == 403  # never without an admin


def test_only_tokens_signed_by_us_are_accepted(monkeypatch):
    import jwt
    from fastapi import HTTPException

    from app.core import security

    secret, claims = "s" * 40, {"sub": "u1", "exp": time.time() + 60}
    monkeypatch.setattr(security.settings, "SUPABASE_JWT_SECRET", secret)
    assert security.decode_supabase_jwt(jwt.encode({**claims, "aud": "authenticated"}, secret, "HS256"))["sub"] == "u1"
    bad = [jwt.encode(claims, "x" * 40, "HS256"), jwt.encode(claims, None, "none"), jwt.encode(claims, secret * 2, "HS512"),
           jwt.encode({**claims, "exp": time.time() - 60}, secret, "HS256"), jwt.encode({"sub": "u1"}, secret, "HS256"), "nonsense"]
    for token in bad:
        with pytest.raises(HTTPException):
            security.decode_supabase_jwt(token)
