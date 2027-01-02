"""Researchers get a paper and papers; officers get a note for the file and the law; everyone else keeps the usual report."""

import pytest

from app.agent import audience, guard
from app.agent.graph import run_agent
from ml_engine.report import references as ref


@pytest.mark.parametrize("text, who", [
    ("I am a researcher", "researcher"), ("I'm a PhD student", "researcher"), ("This is for my thesis", "researcher"),
    ("As a scientist, show me the map of Mumbai", "researcher"), ("मैं एक शोधकर्ता हूँ", "researcher"),
    ("I am an MPCB officer", "officer"), ("I'm a municipal engineer", "officer"), ("मी अधिकारी आहे", "officer"),
    ("I am not a researcher", "general"), ("I am a general user", "general"),
    ("Show me the map of Mumbai", None), ("Which officer do I call?", None), ("What does the research say?", None),
])
def test_who_is_asking(text, who):
    assert audience.said(text) == who


def test_the_role_on_a_form_counts():
    assert audience.of_role("Environmental Scientist") == "researcher"
    assert audience.of_role("Regional Officer") == "officer"
    assert audience.of_role("Shopkeeper") is None


def test_an_unknown_audience_is_dropped():
    assert "audience" not in guard.clean({"audience": "admin"})
    assert guard.clean({"audience": "officer"})["audience"] == "officer"


@pytest.mark.asyncio
@pytest.mark.parametrize("question, word", [
    ("Find relevant papers about NO2 in Andheri", "doi.org"), ("Which published papers support this?", "doi.org"),
    ("Which laws apply to a polluting factory?", "Air Act 1981, s. 31A"), ("What legal powers does MPCB have?", "Air Act 1981, s. 24"),
    ("कौन सा कानून लागू होता है?", "31A"), ("मला शोधनिबंध दाखवा", "doi.org"),
])
async def test_papers_and_laws_are_answered(question, word):
    assert word in (await run_agent(question, f"aud-{question[:12]}"))["response"]


@pytest.mark.asyncio
async def test_limits_are_not_taken_for_laws():
    out = await run_agent("What is the legal limit for NO2?", "aud-limit")
    assert "31A" not in out["response"] and "80" in out["response"]


@pytest.mark.asyncio
async def test_the_chat_remembers_the_reader():
    hello = await run_agent("I am an MPCB officer", "aud-mem")
    assert hello["audience"] == "officer" and "note for the file" in hello["response"]
    case = await run_agent("Build a case for Andheri East on 23 Nov 2025", "aud-mem")
    assert case["audience"] == "officer" and "For your file" in case["response"]
    assert all(a["audience"] == "officer" for a in case["artifacts"])
    back = await run_agent("I am a general user", "aud-mem")
    assert back["audience"] == "general"


@pytest.mark.asyncio
async def test_others_see_no_change():
    out = await run_agent("Build a case for Andheri East on 23 Nov 2025", "aud-none")
    assert out["audience"] == "general" and "For your" not in out["response"]
    assert all("audience" not in a for a in out["artifacts"])


def test_every_law_has_three_languages_and_every_link_is_https():
    for _, link, words in ref.LAWS:
        assert link.startswith("https://") and set(words) == {"en", "hi", "mr"}
    assert all(p[5].startswith("https://") for p in ref.PAPERS.values())
    assert not any("Mvact1988" in link for _, link, _ in ref.LAWS)  # the text from before the 2019 and 2026 amendments


def _text(pdf: bytes) -> str:
    import io

    import pdfplumber
    with pdfplumber.open(io.BytesIO(pdf)) as doc:
        return " ".join(" ".join(p.extract_text() for p in doc.pages).split())


@pytest.mark.asyncio
@pytest.mark.parametrize("who, focus, language, words", [
    ("researcher", None, "hi", ("Abstract\u2014", "Index Terms", "TABLE I", "Fig. 1.", "Studies in India", "A. Siddiqui, P. Chauhan", "et al.", "doi: 10.", "Map mean on station days above", "reads far too low")),
    ("researcher", "case", "en", ("Neighbourhood Case Study", "TABLE I", "doi: 10.")),
    ("officer", None, "en", ("NOTE", "Point for decision", "Designation", "Appendix II: What the law allows", "31A")),
    ("officer", "case", "en", ("NOTE", "Chakala-Andheri East", "Submitted for orders")),
    ("officer", "case", "mr", ("31A",)), ("officer", None, "hi", ("31A",)),
    ("general", None, "en", ("Executive Summary", "Recommendations and Alerts")),
])
async def test_the_pdf_fits_the_reader(monkeypatch, who, focus, language, words):
    from unittest.mock import AsyncMock

    from app.services import reports_service
    monkeypatch.setattr(reports_service, "log_activity", AsyncMock())
    name, box = ("Andheri", "72.84,19.09,72.89,19.14") if focus else ("Mumbai", "72.77,18.88,73.12,19.32")
    res = await reports_service.generate_report(None, "x", name, box, "2025-11-23", "2025-11-23", language=language, use_ai=False,
                                                data_source="upload", focus=focus, audience=who)
    text = _text(b"".join([c async for c in res.body_iterator]))
    assert all(w in text for w in words), [w for w in words if w not in text]
    assert "\u25a0" not in text  # a glyph the font lacks
    if who == "researcher":
        assert "**" not in text and "Starting" in text.title()
        assert res.headers["x-report-language"] == "en"


def test_the_limit_is_judged_by_a_station_and_never_cleared_by_the_map():
    from app.services.site_evidence import limit_check
    from ml_engine.report.station_check import stations
    at = {n.split(",")[0]: (float(a), float(b)) for n, a, b in zip(stations()["name"], stations()["lat"], stations()["lon"])}
    byculla = limit_check(*at["Byculla"], "2025-11-23", 40)
    assert byculla["status"] == "over" and byculla["station"]["name"] == "Byculla" and byculla["station"]["value"] > 80
    half = limit_check(18.977, 72.830, "2026-12-19", 39)  # 62.5: the number and the sentence must agree
    assert f"measured {half['station']['value']} " in half["text"] and "can differ" in half["text"]
    chembur = limit_check(*at["Chembur"], "2025-11-23", 40)
    assert chembur["status"] == "within" and "can differ" not in chembur["text"] and "km away" not in chembur["text"]  # at the station itself
    far = limit_check(18.90, 72.81, "2025-11-23", 40)
    assert far["status"] == "unconfirmed" and far["station"] is None and "cannot clear" in far["text"]
    assert "cannot clear" not in limit_check(18.90, 72.81, "2025-11-23", 90)["text"]


def test_references_follow_ieee():
    assert ref.citation("veefkind").startswith("J. P. Veefkind et al., \u201cTROPOMI")
    assert "vol. 120, pp. 70-83, 2012, doi: 10.1016/" in ref.citation("veefkind")
    assert ref.citation("lee").startswith("H. J. Lee, Y. Liu, and R. B. Chatfield, ") and "Art. no. 159342" in ref.citation("lee")
    assert all("None" not in ref.citation(k) for k in ref.PAPERS)


@pytest.mark.parametrize("language, bmc, local", [("en", "BMC ward office", "local municipal corporation"), ("hi", "BMC वार्ड", "स्थानीय नगर निगम"), ("mr", "BMC विभाग", "स्थानिक महानगरपालिका")])
def test_the_note_names_the_office_of_the_station(monkeypatch, language, bmc, local):
    """The BMC has no say in Navi Mumbai, and one station is not "None of the 1"."""
    from reportlab.platypus import PageBreak

    from ml_engine.report import audience, pdf

    def page_one(*found):
        monkeypatch.setattr(audience, "_stations", lambda _facts: [{"station": n, "value": v, "over": v > 80, "twice": False} for n, v in found])
        monkeypatch.setattr(audience, "_map", lambda *_: [])
        facts = {"area": {"name": "Mumbai", "bbox": (72.8, 18.9, 73.0, 19.3)}, "date": "2026-12-19", "hotspots": [], "drone_lines": ["x"]}
        monkeypatch.setattr(audience.tx, "method_text", lambda *_: "")
        story = audience.officer_story(facts, language, pdf._styles("Helvetica", "Helvetica-Bold", False), 480)
        story = story[:next(i for i, f in enumerate(story) if isinstance(f, PageBreak))]
        return " ".join(f.text for f in story if hasattr(f, "text"))

    assert bmc in page_one(("Byculla", 96.0)) and local not in page_one(("Byculla", 96.0))
    for found in ([("Kopripada-Vashi", 82.0)], [("Byculla", 96.0), ("Kopripada-Vashi", 82.0)]):
        text = page_one(*found)
        assert local in text and bmc not in text
    assert page_one(("Byculla", 40.0)) != page_one(("Byculla", 40.0), ("Worli", 30.0)) and "None of the 1 " not in page_one(("Byculla", 40.0))
