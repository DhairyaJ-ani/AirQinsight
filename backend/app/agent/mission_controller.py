"""Mission Controller — the decision node that fuses all specialist outputs into
a single unified intelligence product (MissionBrief + mission cards).

The controller:
1. Reads every specialist's result from shared state
2. Determines the overall risk level
3. Builds an evidence chain connecting all findings
4. Composes mission cards for the frontend command-center UI
5. Writes the final human-readable response
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.agent.parser import detect_pollutant
from app.agent.state import AgentState, MissionBrief
from app.agent.translations import translate, translate_card
from app.services.reports_service import sources_brief
from app.services.station_forecast_service import NAMES

log = logging.getLogger("agent.mission_controller")


# ── Risk level matrix ─────────────────────────────────────────────────────────

def _compute_risk_level(
    compliance_class: str,
    severity: str,
    trend: str,
    deploy_drone: bool,
) -> str:
    """Fuse signals into a single risk level."""
    if compliance_class == "hazardous":
        return "critical"
    if compliance_class == "investigation":
        if trend == "rising":
            return "high"
        return "high"
    if severity in ("critical", "hazardous"):
        return "high"
    if severity == "elevated" or trend == "rising":
        return "moderate"
    return "low"


RISK_LABELS = {
    "critical": "🔴 CRITICAL",
    "high": "🟠 HIGH",
    "moderate": "🟡 MODERATE",
    "low": "🟢 LOW",
}

RISK_HEADLINES = {
    "critical": "Hazardous conditions detected — immediate action required",
    "high": "Significant pollution event — investigation recommended",
    "moderate": "Elevated levels detected — enhanced monitoring advised",
    "low": "Nothing above the CPCB limit was found",
}


# ── Mission card builders ─────────────────────────────────────────────────────

def _status_card(risk_level: str, headline: str, location: str) -> dict:
    return {
        "type": "status",
        "title": "Mission Status",
        "risk_level": risk_level,
        "icon": "shield",
        "headline": headline,
        "location": location,
        "label": RISK_LABELS.get(risk_level, risk_level),
    }


def _analysis_card(analysis: dict, day: dict | None = None) -> dict | None:
    if not analysis or analysis.get("severity") == "normal" and not analysis.get("anomalies"):
        return None
    return {
        "type": "analysis",
        "title": "Anomaly Intelligence",
        "icon": "alert-triangle",
        "severity": analysis.get("severity", "normal"),
        "anomaly_count": len(analysis.get("anomalies", [])),
        "hotspot_count": len(analysis.get("hotspots", [])),
        "affected_area_km2": analysis.get("affected_area_km2", 0),
        "population_exposed": analysis.get("population_exposed"),
        "sources": analysis.get("sources", []),
        "summary": analysis.get("summary", ""),
        # Answered from CPCB stations: no map was searched, so there are no anomaly or hotspot counts to show
        "station_day": day and {"mean": day["mean"], "stations": len(day["stations"]), "worst": day["worst"][1], "worst_at": day["worst"][0]},
    }


def _forecast_card(forecast: dict) -> dict | None:
    if not forecast or forecast.get("trend_direction") == "unknown":
        return None
    return {
        "type": "forecast",
        "title": "Forecast Intelligence",
        "icon": "trending-up",
        "trend": forecast.get("trend_direction", "unknown"),
        "wind_speed": forecast.get("wind_speed"),
        "wind_from_deg": forecast.get("wind_from_deg"),
        "alert_count": sum(a.get("level") != "info" for a in forecast.get("alerts", [])),  # "info" is good news
        "summary": forecast.get("movement_summary", "").replace("**", ""),  # the card shows plain text
    }


def _compliance_card(compliance: dict) -> dict | None:
    if not compliance:
        return None
    return {
        "type": "compliance",
        "title": "Regulatory Compliance",
        "icon": "shield-check",
        "classification": compliance.get("classification", "advisory"),
        "cpcb_status": compliance.get("cpcb_status", "UNKNOWN"),
        "who_status": compliance.get("who_status", "UNKNOWN"),
        "exceedance_pct": compliance.get("exceedance_pct"),
        "recommended_actions": compliance.get("recommended_actions", []),
        "summary": compliance.get("regulatory_summary", ""),
    }


def _drone_card(drone: dict) -> dict | None:
    if not drone:
        return None
    return {
        "type": "drone",
        "title": "Drone Reconnaissance",
        "icon": "plane",
        "deploy": drone.get("deploy", False),
        "status": drone.get("status", "not_checked"),
        "flight_plan_count": len(drone.get("flight_plans", [])),
        "vlos_ok": drone.get("vlos_ok"),
        "airspace_ok": drone.get("airspace_ok"),
        "battery_ok": drone.get("battery_ok"),
        "weather_ok": drone.get("weather_ok"),
        "decision_reason": drone.get("decision_reason", ""),
        "summary": drone.get("decision_reason", ""),
    }


def _report_card(report: dict) -> dict | None:
    if not report or not report.get("generated"):
        return None
    return {
        "type": "report",
        "title": "Documentation",
        "icon": "file-text",
        "generated": report.get("generated", False),
        "report_type": report.get("report_type", ""),
        "language": report.get("language", "en"),
        "summary": report.get("summary", ""),
    }


def _ensemble_card(ensemble: dict) -> dict | None:
    if not ensemble:
        return None
    return {
        "type": "ensemble",
        "title": "Model Ensemble",
        "icon": "layers",
        **{k: ensemble[k] for k in ("weights", "r2", "model_r2", "spread_pct")},
    }


def _xai_card(xai: dict) -> dict | None:
    if not xai.get("top_contributors"):
        return None
    return {
        "type": "xai",
        "title": "Why the AI Decided This",
        "icon": "sparkles",
        "executive_summary": xai.get("executive_summary", ""),
        "detailed_narrative": xai.get("detailed_narrative", ""),
        "top_contributors": xai.get("top_contributors", []),
        "waterfall_chart_url": xai.get("waterfall_chart_url", ""),
        "bar_chart_url": xai.get("bar_chart_url", ""),
        "base_value": xai.get("base_value", 0.0),
        "predicted_value": xai.get("predicted_value", 0.0),
    }


def _simulator_card(sim: dict) -> dict | None:
    if not sim.get("impact"):
        return None
    return {
        "type": "simulator",
        "title": "Scenario Simulator",
        "icon": "sliders",
        **{k: sim[k] for k in ("scenario_name", "request", "estimated", "impact")},
    }


# ── Mission Controller node ──────────────────────────────────────────────────

async def mission_controller(state: AgentState) -> AgentState:
    """LangGraph node: fuse all specialist outputs into a unified response."""
    analysis = state.get("analysis_result") or {}
    forecast = state.get("forecast_result") or {}
    compliance = state.get("compliance_result") or {}
    drone = state.get("drone_result") or {}
    report = state.get("report_result") or {}
    ensemble = state.get("ensemble_result") or {}
    xai = state.get("xai_result") or {}
    simulator = state.get("simulator_result") or {}

    location = state.get("location", "Study Area")
    intent = state.get("intent", "")

    # Determine overall risk
    risk_level = _compute_risk_level(
        compliance.get("classification", "advisory"),
        analysis.get("severity", "normal"),
        forecast.get("trend_direction", "unknown"),
        drone.get("deploy", False),
    )

    headline = RISK_HEADLINES.get(risk_level, "Assessment complete")
    if compliance.get("cpcb_status") == "NOT ASSESSED":
        headline = "24-hour air-quality limits not checked in this request"
    elif risk_level == "low" and compliance.get("who_status") == "EXCEEDED":
        risk_level, headline = "moderate", "Above the WHO guideline for 24 hours"
    # A question about drones on a stored day is answered with the drone part; the area's analysis stays in the general report
    drone_only = bool(drone.get("day_search"))
    if drone_only:
        plans = len(drone.get("flight_plans", []))
        risk_level = "moderate" if plans else "low"
        headline = f"Drone flight suggested at {plans} place(s)" if plans else "No drone flight needed"
        analysis, forecast, compliance, ensemble, xai, simulator = {}, {}, {}, {}, {}, {}
    sources_only = bool(state.get("sources_asked") and report.get("generated"))
    if sources_only:
        risk_level, headline = "low", "What adds NO₂ here"
        analysis, forecast, compliance, drone, ensemble, xai, simulator = {}, {}, {}, {}, {}, {}, {}
    status_label = RISK_LABELS.get(risk_level, risk_level)

    # Build the evidence chain
    evidence_chain = []
    for specialist in (analysis, forecast, compliance, drone, report, ensemble, xai, simulator):
        evidence_chain.extend(specialist.get("evidence", []))

    # Build actions taken (autonomous workflows that fired)
    actions_taken = list(state.get("autonomous_triggers", []))
    if analysis.get("anomalies"):
        actions_taken.append(f"Detected {len(analysis['anomalies'])} anomalous zone(s)")
    if compliance.get("classification") == "hazardous":
        actions_taken.append("Classified as HAZARDOUS — escalation protocol activated")
    if drone.get("deploy"):
        actions_taken.append(f"Generated {len(drone.get('flight_plans', []))} drone flight plan(s)")
    if report.get("generated"):
        actions_taken.append("Auto-generated regulatory PDF report")
    if ensemble:
        actions_taken.append("Map made by a three-model ensemble")
    if xai.get("top_contributors"):
        actions_taken.append(f"SHAP explanation generated: {len(xai['top_contributors'])} factors identified")
    if simulator.get("scenario_name"):
        actions_taken.append(f"What-If simulation computed: {simulator['scenario_name']}")

    # Build recommended actions from compliance and simulator
    recommended_actions = list(compliance.get("recommended_actions", []))
    if simulator.get("policy_recommendation"):
        recommended_actions.append(simulator["policy_recommendation"])

    # Compose the unified response
    response_parts = []
    response_parts.append(f"## 🛩️ {headline}\n" if drone_only else f"## 🏭 {headline}\n" if sources_only else f"## {status_label} — {headline}\n")
    response_parts.append(f"**Location:** {location}\n")
    if state.get("observation_date") and "forecast" not in (state.get("requested_tasks") or []):  # it may be a default the user did not type
        response_parts.append(f"**Date:** {state['observation_date']}\n")
    asked = detect_pollutant(state.get("user_query", ""))
    if asked != state.get("pollutant", "no2"):
        response_parts.append(f"This analysis is about NO₂: there are no {NAMES[asked]} maps in the chat. "
                              f"For recent readings ask for a {NAMES[asked]} forecast of Mumbai or Delhi.\n")

    # Downscaling ensemble
    if ensemble:
        response_parts.append(
            "**How far to trust the map:** against CPCB stations it was off by 13 to 16 µg/m³ on average (Nov-Dec 2025 and 2026). "
            "It follows good and bad days, but it cannot rank neighbourhoods and it missed all 57 station readings above the limit.\n"
        )

    # Analysis section
    analysis_summary = analysis.get("summary", "")
    if analysis_summary:
        response_parts.append(f"### 🔍 Analysis\n{analysis_summary}\n")

    # XAI Explanation section (Feature 2)
    if xai.get("executive_summary"):
        response_parts.append(f"### 💡 Why the AI Decided This (SHAP Explainability)\n{xai['executive_summary']}\n")
        if xai.get("detailed_narrative"):
            response_parts.append(f"{xai['detailed_narrative']}\n")

    # Forecast section
    forecast_summary = forecast.get("movement_summary", "")
    if forecast_summary:
        response_parts.append(f"### 📈 Forecast\n{forecast_summary}\n")

    # Simulator section (Feature 3)
    if simulator.get("executive_summary"):
        response_parts.append(
            f"### 🧪 What-If Scenario Analysis ({simulator.get('scenario_name')})\n"
            f"{simulator['executive_summary']}\n"
        )

    # Compliance section
    compliance_summary = compliance.get("regulatory_summary", "")
    if compliance_summary:
        response_parts.append(f"### 📋 Regulatory Compliance\n{compliance_summary}\n")

    # Drone section
    if drone.get("decision_reason"):
        response_parts.append(f"### 🛩️ Drone Assessment\n{drone['decision_reason']}\n")

    if sources_only:
        response_parts.append("\n".join(await asyncio.to_thread(sources_brief, state.get("bbox", ""), state.get("observation_date", "")[:10], state.get("language", "en"))) + "\n")

    # Report section
    if report.get("generated"):
        summary = ("The PDF below holds these places, a flight plan for each and the pre-flight checklist." if drone_only and drone.get("flight_plans")
                   else report.get("summary", "Report generated."))
        if sources_only:
            summary = "The PDF below holds these shares and hotspots."
        report = {**report, "summary": summary}
        response_parts.append(f"### 📄 Report\n{summary}\n")

    # Recommended actions
    if recommended_actions:
        response_parts.append("### ⚡ Recommended Actions")
        for action in recommended_actions:
            response_parts.append(f"- {action}")
        response_parts.append("")

    # Evidence footer
    if evidence_chain:
        response_parts.append(
            "\n---\n*Evidence trail: "
            + " → ".join(evidence_chain[:7])
            + ("..." if len(evidence_chain) > 7 else "")
            + "*"
        )

    # Build mission cards for the frontend
    cards = [] if drone_only or sources_only else [_status_card(risk_level, headline, location)]
    for builder, data in [
        (_ensemble_card, ensemble),
        (_xai_card, xai),
        (lambda a: _analysis_card(a, state.get("station_day")), analysis),
        (_forecast_card, forecast),
        (_simulator_card, simulator),
        (_compliance_card, compliance),
        (_drone_card, drone),
        (_report_card, report),
    ]:
        card = builder(data)
        if card:
            cards.append(card)

    language = state.get("language", "en")
    response = translate("\n".join(response_parts), language)
    cards = [translate_card(card, language) for card in cards]

    # Active specialists list
    active = []
    if analysis.get("summary"):
        active.append("analysis")
    if forecast.get("movement_summary"):
        active.append("forecast")
    if compliance.get("classification"):
        active.append("compliance")
    if drone.get("decision_reason"):
        active.append("drone")
    if report.get("generated"):
        active.append("report")
    if ensemble:
        active.append("ensemble")
    if xai.get("executive_summary"):
        active.append("xai")
    if simulator.get("executive_summary"):
        active.append("simulator")

    mission_brief = MissionBrief(
        risk_level=risk_level,
        status_label=status_label,
        headline=translate(headline, language),
        situation=response,
        actions_taken=actions_taken,
        recommended_actions=[translate(a, language) for a in recommended_actions],
        evidence_chain=evidence_chain,
        artifacts=state.get("artifacts", []),
    )

    return {
        **state,
        "mission_brief": mission_brief,
        "mission_cards": cards,
        "active_specialists": active,
        "response": response,
        "status": "done",
    }
