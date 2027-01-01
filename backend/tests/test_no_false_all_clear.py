"""The map misses station readings above the CPCB limit, so it may never call the air safe on its own."""
import pytest

from app.agent.specialists import compliance_agent

NORMAL = {"analysis_result": {"severity": "normal", "anomalies": []}, "pollutant": "no2",
          "tool_results": {"analysis": {"data": {"current": {"mean": 31.4, "pct_vs_naaqs": -61}}}}}
MUMBAI = "72.77,18.865,73.12,19.32"


@pytest.mark.asyncio
@pytest.mark.parametrize(("date", "bbox", "status", "says"), [
    ("2025-11-23", MUMBAI, "EXCEEDED", "Siddharth Nagar-Worli 103"),       # four stations above 80, the map at 31
    ("2025-11-23", "77.5,12.9,77.6,13.0", "NOT CONFIRMED", "No CPCB station reading"),  # Bengaluru: nothing stored
])
async def test_stations_decide(date, bbox, status, says):
    out = (await compliance_agent({**NORMAL, "observation_date": date, "bbox": bbox}))["compliance_result"]
    assert out["cpcb_status"] == status and says in out["regulatory_summary"]
    assert "No immediate action required" not in " ".join(out["recommended_actions"])


@pytest.mark.parametrize("lang", ["en", "hi", "mr"])
def test_the_report_names_the_stations_above_the_limit(lang):
    from ml_engine.report import texts

    facts = {"date": "2025-11-23", "area": {"bbox": [72.77, 18.865, 73.12, 19.32]}, "current": {"status": "normal"},
             "forecast": {"alerts": []}}
    assert "Siddharth Nagar-Worli 103" in texts.status_text(facts, lang)
    assert "Byculla" in texts.recommendations(facts, lang)[0]
    assert texts.shown_status(facts) == "elevated"  # no green "Normal" banner
