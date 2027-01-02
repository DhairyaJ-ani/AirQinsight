"""Specialist agent nodes — each wraps an existing backend module and produces
structured, explainable output for the mission controller.

Every specialist:
1. Calls existing business logic (analysis.py, flightplan.py, haze.py, etc.)
2. Interprets the raw data into a human-readable explanation
3. Attaches evidence citations so the mission controller can explain its reasoning
4. Writes its result into the shared AgentState

These nodes are designed to be composed inside the LangGraph workflow; they never
duplicate the underlying analysis — they only *interpret* it.

Pollutant-awareness
-------------------
All specialists read ``state["pollutant"]`` and look up thresholds from
``ml_engine.pollutant_registry`` rather than hardcoding NO₂ values.
The compliance_agent additionally checks ``measurement_type`` to prevent
satellite column data from being compared against surface NAAQS thresholds.
"""

from __future__ import annotations

import logging
import re
import math
import re
from typing import Any

from app.agent import indic
from app.agent.parser import detect_pollutant
from app.agent.state import (
    AgentState,
    AnomalyResult,
    ComplianceResult,
    DroneResult,
    EnsembleConfidenceResult,
    ForecastResult,
    ReportResult,
    SimulatorResult,
    XAIResult,
)

log = logging.getLogger("agent.specialists")


# ── Pollutant-registry helpers ────────────────────────────────────────────────

def _get_naaqs_24h(pollutant: str) -> float | None:
    """Return the CPCB NAAQS 24-hour threshold (µg/m³) for a pollutant, or None."""
    try:
        from ml_engine.pollutant_config import get_pollutant
        return get_pollutant(pollutant).naaqs_24h
    except Exception:
        return None


def _get_who_24h(pollutant: str) -> float | None:
    """Return the WHO 24-hour guideline (µg/m³) for a pollutant, or None."""
    from ml_engine.compliance import WHO_24H
    return WHO_24H.get(pollutant.lower())


def _get_model_capability(pollutant: str) -> str:
    """Return the best model capability for a pollutant from the registry."""
    try:
        from ml_engine.pollutant_registry import get_registry_entry
        return get_registry_entry(pollutant).best_model_capability()
    except Exception:
        return "unsupported"


# ── Legacy constants — kept for backward compat with existing tests ────────────
# These are NO₂ values.  New code should use _get_naaqs_24h() / _get_who_24h().
NAAQS_24H = 80.0   # µg/m³ NO₂
WHO_24H = 25.0      # µg/m³ NO₂


# ─────────────────────────────────────────────────────────────────────────────
# 1. ANALYSIS AGENT
# ─────────────────────────────────────────────────────────────────────────────

def _severity_label(mean: float, naaqs_24h: float | None = None) -> str:
    """Severity relative to NAAQS 24-h threshold. Uses NO2 defaults if threshold not given."""
    threshold = naaqs_24h if naaqs_24h is not None else NAAQS_24H
    if mean > threshold * 2.25:
        return "hazardous"
    if mean > threshold:
        return "critical"
    if mean > threshold * 0.5:
        return "elevated"
    return "normal"


def _explain_anomaly(a: dict, limit: float | None = NAAQS_24H) -> str:
    """One-sentence explanation of a single anomaly."""
    kinds = a.get("kinds", [])
    near = a.get("near", "unknown location")
    value = a.get("value", 0)
    reasons = a.get("reasons", [])

    kind_text = []
    if "exceedance" in kinds:
        kind_text.append(f"exceeds CPCB 24-h limit ({value:.0f} vs {limit or NAAQS_24H:.0f} µg/m³)")
    if "spike" in kinds:
        baseline = a.get("baseline")
        bl_text = f" (baseline {baseline:.0f})" if baseline is not None else ""
        kind_text.append(f"unusual spike to {value:.0f} µg/m³{bl_text}")
    if "local_source" in kinds:
        kind_text.append("pollution produced locally (higher than upwind air)")

    reason_map = {
        "traffic": "heavy traffic corridor",
        "power_plant": "nearby power plant",
        "dense_urban": "dense urban activity",
        "unlisted": "possible unlisted emission source",
        "stagnant": "stagnant wind trapping pollutants",
        "low_mixing": "shallow boundary layer concentrating emissions",
    }
    reason_text = ", ".join(reason_map.get(r, r) for r in reasons)

    return (
        f"**{near}**: {'; '.join(kind_text) or f'{value:.0f} µg/m³'}. "
        f"Likely causes: {reason_text or 'under investigation'}."
    )


DAY_LIMITS = ("no2", "pm25", "pm10", "so2")  # the CPCB limits for O3 and CO are for 8 hours


async def _station_day(state: AgentState) -> dict | None:
    """The last 24 h at the CPCB stations when the user asks about now or the coming hours."""
    import asyncio

    from app.agent.tools import _bbox_parts
    from app.agent.validators import live_city
    from app.services.station_forecast_service import last_day

    if "forecast" not in state.get("requested_tasks", []) or not live_city(state):
        return None
    try:
        return await asyncio.to_thread(last_day, _bbox_parts(state["bbox"]), detect_pollutant(state.get("user_query", "")))
    except Exception as exc:  # noqa: BLE001 - CPCB feed outage: the forecast agent says so
        log.warning("No station readings of the last day: %s", exc)
        return None


def _station_day_result(day: dict) -> AnomalyResult:
    """What the stations measured in the last 24 h, in words."""
    from app.services.station_forecast_service import NAMES

    name, stations = NAMES[day["pollutant"]], day["stations"]
    where = f"{len(stations)} CPCB stations in {day['city']}" if day["whole_city"] else f"{stations[0]['name']} CPCB station"
    lines = [f"{name} measured in the 24 hours to {day['until']}, {where}:", f"• Average: {day['mean']:.0f} µg/m³"]
    if day["whole_city"]:
        lines.append("• Highest daily averages: " + ", ".join(f"{s['name']} ({s['mean']:.0f})" for s in stations[:3]))
    lines.append(f"• Worst hour: {day['worst'][0]} ({day['worst'][1]} µg/m³), cleanest hour: {day['best'][0]} ({day['best'][1]} µg/m³)")
    limit = _get_naaqs_24h(day["pollutant"]) if day["pollutant"] in DAY_LIMITS else None
    return AnomalyResult(
        hotspots=[], anomalies=[], summary="\n".join(lines), severity=_severity_label(day["mean"], limit) if limit else "normal",
        affected_area_km2=0, population_exposed=None, sources=[],
        evidence=[f"analysis_agent: {len(stations)} CPCB station(s), 24 h to {day['until']}, mean={day['mean']} µg/m³"])


NO_MAP = "No map is stored for this place and day. Ready to use: Mumbai, 1 November to 31 December 2025 and 1 November to 20 December 2026. The chat uses stored maps only."


async def analysis_agent(state: AgentState) -> AgentState:
    """Interpret analysis.py results into structured explanations."""
    tool_results = state.get("tool_results", {})
    raw = tool_results.get("analysis", tool_results.get("report", {}))
    data = raw.get("data", {}) if isinstance(raw, dict) else {}

    # Resolve per-pollutant thresholds
    pollutant = state.get("pollutant", "no2")
    naaqs_24h = _get_naaqs_24h(pollutant)
    measurement_type = state.get("measurement_type", "surface_concentration")

    if not data or raw.get("status") != "success":
        if day := await _station_day(state):
            return {**state, "station_day": day, "analysis_result": _station_day_result(day)}
        return {
            **state,
            "analysis_result": AnomalyResult(
                hotspots=[], anomalies=[], summary=NO_MAP if any(r.get("status") == "error" for r in tool_results.values()) or "hotspot" in tool_results else "No analysis data available.",
                severity="normal", affected_area_km2=0, population_exposed=None,
                sources=[], evidence=["analysis_agent: no raw data from analysis tool"],
            ),
        }

    current = data.get("current", {})
    hotspots = data.get("hotspots", [])
    anomalies = data.get("anomalies", [])
    population = data.get("population", {})
    mean_val = current.get("mean", 0)
    severity = _severity_label(mean_val, naaqs_24h=naaqs_24h)
    display_name = pollutant.upper()
    units = state.get("pollutant_units", "µg/m³")

    # Build explanations
    explanations = [_explain_anomaly(a, naaqs_24h) for a in anomalies]
    hotspot_explanations = []
    for h in hotspots[:3]:
        sources = h.get("sources", [])
        source_text = ", ".join(sources) if sources else "background"
        hotspot_explanations.append(
            f"High value {h.get('rank', '?')} on the map (not a proven hotspot), near **{h.get('near', '?')}**: "
            f"{h.get('value', 0):.0f} {units} ({h.get('band', 'unknown')} band). Sources: {source_text}."
        )

    total_area = sum(a.get("area_km2", 0) for a in anomalies)
    all_sources = list({s for a in anomalies for s in a.get("reasons", [])})
    pop_exposed = None
    if population:
        pop_exposed = population.get("above_naaqs")

    # Note if measurement is column type — cannot compare to surface NAAQS
    mtype_note = ""
    if measurement_type == "satellite_column":
        mtype_note = (
            f"\n\n⚠️ **Note:** Values are {measurement_type} data ({units}), "
            "NOT surface concentration. Direct NAAQS comparison is not valid."
        )

    summary_parts = [
        f"Area mean {display_name} is **{mean_val:.1f} {units}** ({severity.upper()}).{mtype_note}",
    ]
    pct = current.get("pct_vs_naaqs")
    if pct is not None and measurement_type == "surface_concentration":
        direction = "above" if pct > 0 else "below"
        summary_parts.append(f"This is {abs(pct):.0f}% {direction} the CPCB 24-h limit.")
    if anomalies:
        summary_parts.append(f"**{len(anomalies)} anomalous zone(s)** detected covering {total_area:.1f} km².")
    if hotspot_explanations:
        summary_parts.append("\n".join(hotspot_explanations))
    if explanations:
        summary_parts.append("**Anomaly details:**\n" + "\n".join(f"• {e}" for e in explanations))

    evidence = [
        f"analysis_agent: pollutant={pollutant}, mean={mean_val:.1f} {units}, severity={severity}",
        f"analysis_agent: measurement_type={measurement_type}",
        f"analysis_agent: {len(anomalies)} anomalies, {len(hotspots)} hotspots",
        f"analysis_agent: sources={all_sources}",
    ]
    if pop_exposed is not None:
        evidence.append(f"analysis_agent: population_above_naaqs={pop_exposed}")

    return {
        **state,
        "analysis_result": AnomalyResult(
            hotspots=hotspots,
            anomalies=anomalies,
            summary="\n\n".join(summary_parts),
            severity=severity,
            affected_area_km2=round(total_area, 1),
            population_exposed=pop_exposed,
            sources=all_sources,
            evidence=evidence,
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. FORECAST AGENT
# ─────────────────────────────────────────────────────────────────────────────

def _compass(deg: float) -> str:
    names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
             "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return names[int(((deg % 360) + 11.25) // 22.5) % 16]


def _alert_text(alert: dict) -> str:
    code = alert.get("code", "")
    hours = alert.get("hours", "?")
    share = alert.get("share", 0)
    place = alert.get("place", "")
    texts = {
        "persisting": f"⚠️ CPCB exceedance **persists** through +{hours}h ({share*100:.0f}% of area above limit).",
        "exceedance_expected": f"⚠️ CPCB exceedance **expected** by +{hours}h ({share*100:.0f}% of area).",
        "improving": f"✅ Conditions **improving** — exceedance share dropping to {share*100:.0f}% by +{hours}h.",
        "localized_peak": f"⚠️ Localized peak expected near **{place}** by +{hours}h.",
        "no_exceedance": "The map's forecast stays below the CPCB limit; it can miss peaks at single stations.",
    }
    return texts.get(code, f"Alert: {code} at +{hours}h")


async def _live_forecast(state: AgentState) -> tuple[str, str] | None:
    """(text, trend) of the live station forecast when it answers the user's forecast question."""
    import asyncio
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from app.agent.parser import asked_until
    from app.agent.tools import _bbox_parts
    from app.agent.validators import live_city
    from app.services.station_forecast_service import forecast_text

    if "forecast" not in state.get("requested_tasks", []) or not live_city(state):
        return None
    now = datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
    query = state.get("user_query", "")
    try:
        return await asyncio.to_thread(forecast_text, _bbox_parts(state["bbox"]), now, detect_pollutant(query), asked_until(query))
    except LookupError as exc:  # says how old the readings are
        return str(exc), "unknown"
    except Exception as exc:  # noqa: BLE001 - CPCB feed outage: the rest of the answer still stands
        log.warning("Live station forecast unavailable: %s", exc)
        return "The CPCB station forecast is not available right now.", "unknown"


def _map_forecast_text(fc: dict) -> str:
    """Hourly figures of the physics forecast made from a past day's ground-level map (``run_forecast``)."""
    from datetime import date

    day = lambda iso: date.fromisoformat(iso).strftime("%d %b %Y")  # noqa: E731
    west, south, east, north = fc["map_bbox"]
    width, height = (east - west) * 111.32 * math.cos(math.radians((south + north) / 2)), (north - south) * 111.32
    lines = [f"NO₂ forecast (wind and dispersion physics) from the {day(fc['map_date'])} map, {width:.0f} × {height:.0f} km, "
             "in hours after the satellite pass (about 13:30):",
             *(f"• +{h['hours']} h: average {h['mean']:.0f} µg/m³, highest spot {h['max']:.0f} µg/m³" for h in fc["horizons"])]
    if fc["map_date"] != fc["requested_date"]:
        lines.insert(0, f"⚠️ There is no map for {day(fc['requested_date'])} yet, so this uses the closest stored one, from "
                        f"**{day(fc['map_date'])}**. If the satellite data allows, the right map is being made now: ask again in a few minutes.")
    return "\n".join(lines)


async def forecast_agent(state: AgentState) -> AgentState:
    """Interpret forecast data into movement summaries and alerts."""
    live = await _live_forecast(state)
    tool_results = state.get("tool_results", {})
    raw = tool_results.get("forecast", {})

    # Also check analysis result for forecast data embedded in report
    analysis_data = {}
    ar = tool_results.get("analysis", tool_results.get("report", {}))
    if isinstance(ar, dict) and ar.get("status") == "success":
        analysis_data = ar.get("data", {})

    forecast_data = {}
    if isinstance(raw, dict) and raw.get("status") == "success":
        forecast_data = raw.get("data", {})

    # Extract forecast info from analysis data if direct forecast is empty
    fc = analysis_data.get("forecast", forecast_data) or {}
    horizons = fc.get("horizons", [])
    alerts = fc.get("alerts", [])
    wind_speed = fc.get("wind_speed")
    wind_from = fc.get("wind_from_deg")

    if not horizons and not alerts:
        making = isinstance(raw, dict) and "processing" in str(raw.get("error", ""))
        summary, trend = live or (("The map for this place and date is being made now. Ask again in a few minutes."
                                   if making else "No forecast data available."), "unknown")
        return {
            **state,
            **({"pollutant": detect_pollutant(state.get("user_query", ""))} if live else {}),
            "forecast_result": ForecastResult(
                horizons=[], alerts=[], wind_speed=None, wind_from_deg=None,
                movement_summary=summary,
                trend_direction=trend,
                evidence=["forecast_agent: CPCB station forecast" if live else "forecast_agent: no forecast data in tool results"],
            ),
        }

    # Build movement summary
    movement_parts = [live[0]] if live else [_map_forecast_text(fc)] if fc.get("map_date") else []
    if wind_speed is not None and wind_from is not None:
        compass = _compass(wind_from)
        movement_parts.append(
            f"Wind from {compass} ({wind_from:.0f}°) at {wind_speed:.1f} m/s."
        )
        if wind_speed < 1.5:
            movement_parts.append("**Stagnant conditions** — pollutants will accumulate locally.")
        elif wind_speed > 5:
            movement_parts.append("Moderate-to-strong wind — plume dispersal expected downwind.")

    if horizons:
        first = horizons[0]
        last = horizons[-1]
        if last["mean"] > first["mean"] + 5:
            trend = "rising"
            movement_parts.append(
                f"Mean NO₂ **rising** from {first['mean']:.0f} to {last['mean']:.0f} µg/m³ "
                f"over {last['hours']}h."
            )
        elif last["mean"] < first["mean"] - 5:
            trend = "falling"
            movement_parts.append(
                f"Mean NO₂ **falling** from {first['mean']:.0f} to {last['mean']:.0f} µg/m³ "
                f"over {last['hours']}h."
            )
        else:
            trend = "stable"
            movement_parts.append(
                "Mean NO₂ **stable** around " + "–".join(dict.fromkeys(f"{h['mean']:.0f}" for h in (first, last))) + " µg/m³."
            )
    else:
        trend = "unknown"

    alert_texts = [_alert_text(a) for a in alerts]
    if alert_texts:
        movement_parts.append("\n".join(alert_texts))

    evidence = [
        f"forecast_agent: wind={wind_speed} m/s from {wind_from}°",
        f"forecast_agent: {len(horizons)} horizon(s), {len(alerts)} alert(s)",
        f"forecast_agent: trend={trend}",
    ]

    return {
        **state,
        "forecast_result": ForecastResult(
            horizons=horizons,
            alerts=alerts,
            wind_speed=wind_speed,
            wind_from_deg=wind_from,
            movement_summary="\n\n".join(movement_parts),
            trend_direction=trend,
            evidence=evidence,
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. COMPLIANCE AGENT
# ─────────────────────────────────────────────────────────────────────────────

def _measured_that_day(state: AgentState) -> list[tuple[str, float]]:
    """CPCB station averages in the asked area on the asked day (stored readings, no request to OpenAQ)."""
    from ml_engine.report.station_check import measured

    try:
        west, south, east, north = (float(v) for v in state["bbox"].split(","))
    except (KeyError, AttributeError, ValueError):
        return []
    return measured(state.get("observation_date", "")[:10], (west, south, east, north))


def _street_that_day(state: AgentState) -> str:
    """Street readings that were uploaded for the asked area and day; they never decide the official status."""
    from app.services import street_readings

    try:
        west, south, east, north = (float(v) for v in state["bbox"].split(","))
    except (KeyError, AttributeError, ValueError):
        return ""
    return street_readings.text(state.get("observation_date", "")[:10], (west, south, east, north), between="\n")


async def compliance_agent(state: AgentState) -> AgentState:
    """Classify the situation against CPCB & WHO guidelines and recommend actions.

    CRITICAL: This agent checks that the input measurement_type is
    'surface_concentration' before comparing values to NAAQS thresholds.
    Satellite column data cannot be compared to surface standards.
    """
    analysis = state.get("analysis_result") or {}
    forecast = state.get("forecast_result") or {}
    day = state.get("station_day")
    pollutant = day["pollutant"] if day else state.get("pollutant", "no2")
    measurement_type = state.get("measurement_type", "surface_concentration")

    # Resolve pollutant-specific thresholds
    pol_naaqs_24h = _get_naaqs_24h(pollutant)
    pol_who_24h = _get_who_24h(pollutant)
    model_cap = _get_model_capability(pollutant)

    # Block satellite column from NAAQS comparison
    measurement_type_warning: str | None = None
    if measurement_type == "satellite_column":
        measurement_type_warning = (
            f"CRITICAL: Input data is {measurement_type} — atmospheric column data (µmol/m²). "
            "This CANNOT be directly compared to CPCB NAAQS surface concentration thresholds. "
            "A surface-level downscaling or ground-station measurement is required for compliance assessment. "
            "Results below are indicative only and do NOT constitute a compliance determination."
        )
        log.warning(
            "compliance_agent: satellite_column data passed for pollutant=%s — "
            "compliance comparison is not scientifically valid", pollutant
        )

    severity = analysis.get("severity", "normal")
    anomalies = analysis.get("anomalies", [])
    alerts = forecast.get("alerts", [])
    trend = forecast.get("trend_direction", "unknown")
    wind_speed = forecast.get("wind_speed")

    # Classification logic
    # the area average above the limit is an exceedance too, not only a single flagged zone
    has_exceedance = severity in ("critical", "hazardous") or any("exceedance" in a.get("kinds", []) for a in anomalies)
    has_spike = any("spike" in a.get("kinds", []) for a in anomalies)
    persisting = any(a.get("code") == "persisting" for a in alerts)
    expected = any(a.get("code") == "exceedance_expected" for a in alerts)

    # Downgrade to advisory if data is column type (not surface)
    if measurement_type == "satellite_column":
        classification = "advisory"  # Cannot classify as investigation/hazardous without surface data
    elif severity == "hazardous" or (has_exceedance and persisting):
        classification = "hazardous"
    elif has_exceedance or has_spike or expected:
        classification = "investigation"
    else:
        classification = "advisory"

    # Without a 24-hour analysis there is nothing to hold against the limits (a forecast or map alone is not one)
    tool_results = state.get("tool_results", {})
    ar = tool_results.get("analysis", tool_results.get("report", {}))
    assessed = bool(anomalies) or severity != "normal" or bool(isinstance(ar, dict) and ar.get("data"))

    # CPCB / WHO status strings
    if measurement_type == "satellite_column":
        cpcb_status = "CANNOT_ASSESS (column data)"
        who_status = "CANNOT_ASSESS (column data)"
    elif not assessed:
        cpcb_status = "AT RISK" if expected or persisting else "NOT ASSESSED"  # a forecast can still warn
        who_status = "NOT ASSESSED"
    else:
        cpcb_status = "EXCEEDED" if has_exceedance else ("AT RISK" if expected else "NOT CONFIRMED")
        mean = ((ar.get("data") or {}).get("current") or {}).get("mean") if isinstance(ar, dict) else None
        above_who = mean is not None and pol_who_24h is not None and mean > pol_who_24h
        who_status = "EXCEEDED" if above_who or severity in ("elevated", "critical", "hazardous") else "NOT CONFIRMED"

    # Live question: each station's own average of the last 24 hours against the limits
    day_line, over, street = None, [], ""
    if day and pollutant in DAY_LIMITS:
        means = [s["mean"] for s in day["stations"]]
        over_cpcb, over_who = (sum(m > limit for m in means) for limit in (pol_naaqs_24h, pol_who_24h))
        cpcb_status, who_status = ("EXCEEDED" if n else "WITHIN LIMITS" for n in (over_cpcb, over_who))
        assessed, classification = True, "investigation" if over_cpcb else "advisory"
        day_line = (f"Average of the 24 hours to {day['until']}: {over_cpcb} of {len(means)} station(s) above the CPCB limit, "
                    f"{over_who} of {len(means)} above the WHO guideline.")
    elif day:
        day_line = f"The CPCB limit for {pollutant.upper()} is for 8 hours, so the daily average is not held against it."

    # Past day: the stations decide. The map missed every station reading above the CPCB limit in our check, so on
    # its own it can never say that the air was within limits.
    elif assessed and pollutant == "no2" and measurement_type != "satellite_column":
        measured = _measured_that_day(state)
        over = [(name, v) for name, v in measured if v > pol_naaqs_24h]
        if over:
            cpcb_status = who_status = "EXCEEDED"
            classification = "investigation" if classification == "advisory" else classification
            named = ", ".join(f"{name} {v:.0f}" for name, v in over[:4])
            day_line = (f"{len(over)} of {len(measured)} CPCB station(s) measured more than the limit that day: {named} µg/m³. "
                        "The map alone does not show this.")
        elif measured:
            cpcb_status = cpcb_status if cpcb_status != "NOT CONFIRMED" else "NO STATION ABOVE"
            who_status = "EXCEEDED" if measured[0][1] > pol_who_24h else who_status
            day_line = (f"Highest of {len(measured)} CPCB station(s) that day: {measured[0][0]}, {measured[0][1]:.0f} µg/m³. "
                        "Places without a station may differ.")
        else:
            day_line = "No CPCB station reading for this area and day, so the map alone cannot confirm the limits."
        street = _street_that_day(state)

    # Exceedance percentage from analysis data
    current = ar.get("data", {}).get("current", {}) if isinstance(ar, dict) else {}
    exceedance_pct = current.get("pct_vs_naaqs") if measurement_type == "surface_concentration" else None

    # Recommended actions
    actions = []
    if measurement_type == "satellite_column":
        actions.append(
            "📡 Surface concentration measurement (ground station or downscaled raster) "
            "required before issuing any compliance determination."
        )
    elif classification == "hazardous":
        actions.extend([
            "🚨 Issue public health advisory for the affected area immediately.",
            f"📋 Notify CPCB/SPCB regional office of sustained {pollutant.upper()} exceedance.",
            "🚫 Consider temporary emission restrictions (construction, traffic diversions).",
            "🏥 Alert healthcare facilities for increased respiratory cases.",
        ])
    elif day and classification == "investigation":
        worst = [s["name"] for s in day["stations"] if s["mean"] > pol_naaqs_24h][:3]
        actions.extend([
            f"🔍 Look for sources first around: {', '.join(worst)}.",
            f"📋 Notify CPCB/SPCB regional office of the {pollutant.upper()} exceedance.",
        ])
    elif over:
        actions.extend([
            f"🔍 Look for sources first around: {', '.join(name for name, _ in over[:3])}.",
            f"📋 Notify CPCB/SPCB regional office of the {pollutant.upper()} exceedance.",
        ])
    elif classification == "investigation":
        actions.extend([
            "🔍 Dispatch field inspection team to identified hotspot(s).",
            f"📊 Cross-reference with industrial emission permits in the area ({pollutant.upper()} sources).",
        ])
        if has_spike:
            actions.append("⚡ Investigate unlisted emission sources — spike detected against baseline.")
        if expected:
            actions.append("⏰ Pre-position monitoring equipment before forecast exceedance window.")
    else:
        actions.append("✅ Continue routine monitoring. No immediate action required." if cpcb_status in ("WITHIN LIMITS", "NO STATION ABOVE") else
                       "ℹ️ Check a CPCB station or measure on site before calling this area safe." if assessed else
                       "ℹ️ Ask for an analysis of a date to check the 24-hour CPCB and WHO limits.")
        if trend == "rising":
            actions.append("📈 Trend is rising — increase monitoring frequency.")

    # Model capability warning
    if model_cap == "unsupported":
        actions.append(
            f"⚠️ No validated model is available for {pollutant.upper()}. "
            "Predictions shown are not scientifically validated."
        )
    elif model_cap == "experimental":
        actions.append(
            f"🔬 {pollutant.upper()} model is experimental. Results should be treated as indicative only."
        )

    # Regulatory summary
    naaqs_str = f"{pol_naaqs_24h:.0f} µg/m³" if pol_naaqs_24h is not None else "no 24-h standard"
    who_str = f"{pol_who_24h:.0f} µg/m³" if pol_who_24h is not None else "no 24-h guideline"
    summary_parts = [
        f"**Classification: {classification.upper()}** ({pollutant.upper()})",
        f"CPCB NAAQS 24-h ({naaqs_str}): **{cpcb_status}**",
        f"WHO 24-h ({who_str}): **{who_status}**",
    ]
    if day_line:
        summary_parts.append(day_line)
    if street:
        summary_parts.append(street)
    if measurement_type_warning:
        summary_parts.insert(0, f"⚠️ {measurement_type_warning}")
    if exceedance_pct is not None:
        summary_parts.append(
            f"The map's average is {abs(exceedance_pct):.0f}% {'above' if exceedance_pct > 0 else 'below'} CPCB limit."
        )

    evidence = [
        f"compliance_agent: pollutant={pollutant}, classification={classification}",
        f"compliance_agent: measurement_type={measurement_type}",
        f"compliance_agent: cpcb={cpcb_status}, who={who_status}",
        f"compliance_agent: model_capability={model_cap}",
        f"compliance_agent: exceedance_anomalies={len([a for a in anomalies if 'exceedance' in a.get('kinds', [])])}",
        f"compliance_agent: forecast_trend={trend}",
    ]

    return {
        **state,
        "compliance_result": ComplianceResult(
            classification=classification,
            cpcb_status=cpcb_status,
            who_status=who_status,
            exceedance_pct=exceedance_pct,
            recommended_actions=actions,
            regulatory_summary="\n".join(summary_parts),
            evidence=evidence,
            measurement_type_warning=measurement_type_warning,
            averaging_period="24h",
            standard_name="India NAAQS 2009",
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. DRONE MISSION AGENT
# ─────────────────────────────────────────────────────────────────────────────

def _station_day_drone(day: dict, bbox: tuple[float, float, float, float], place: str) -> DroneResult:
    """Where a flight adds to what the CPCB stations measure, and whether it could take off this hour."""
    from app.services import flight_service
    from ml_engine.report.station_check import VERIFY_KM

    station = day["stations"][0]["name"]
    nothing = {"deploy": False, "flight_plans": [], "haze_summary": None,
               "vlos_ok": None, "airspace_ok": None, "battery_ok": None, "weather_ok": None}
    if day["whole_city"]:
        target = flight_service.best_target() if day["city"] == "Mumbai" else None  # the maps cover Mumbai only
        if target is None:
            return DroneResult(**nothing, status="not_checked", evidence=["drone_agent: no target"], decision_reason=(
                f"{len(day['stations'])} CPCB stations measure {day['city']}. A drone adds most more than {VERIFY_KM:.0f} km from a "
                "station: ask about one neighbourhood to see whether it has one."))
        lat, lon, near = target["lat"], target["lon"], target["near"]
        why = (f"{len(day['stations'])} CPCB stations measure {day['city']}. A drone adds most around {near}: usually above its "
               f"surroundings ({target['above']} of {target['days']} clear days), {target['km']} km from the nearest station.")
    elif day["nearest_km"] <= VERIFY_KM:
        return DroneResult(**nothing, status="not_needed", evidence=[f"drone_agent: {station} station covers the area"],
                           decision_reason=f"No drone needed: {station} CPCB station is {day['nearest_km']} km away and measures this area.")
    else:
        lat, lon, near = (bbox[1] + bbox[3]) / 2, (bbox[0] + bbox[2]) / 2, place
        why = f"The nearest CPCB station, {station}, is {day['nearest_km']} km away, so a measurement here would add new information."
    flight = flight_service.check_flight(lat, lon, near)
    return DroneResult(**{**nothing, **{k: flight[k] for k in ("vlos_ok", "airspace_ok", "battery_ok", "weather_ok", "status")}},
                       decision_reason="\n".join([why, *flight["lines"]]),
                       evidence=[f"drone_agent: target {near} ({lat:.3f}, {lon:.3f}), status={flight['status']}, wind from NOAA GFS"])


async def _asked_day_drone(state: AgentState) -> DroneResult:
    """The answer to a question about drones on a past day."""
    import asyncio

    from app.agent.tools import _bbox_parts
    from app.services import flight_service

    try:
        mission = await asyncio.to_thread(flight_service.day_mission, state.get("observation_date", "")[:10],
                                          _bbox_parts(state.get("bbox")), state.get("location", "this area"))
    except LookupError as exc:
        log.info("No drone search: %s", exc)
        return DroneResult(
            deploy=False, flight_plans=[], haze_summary=None, vlos_ok=None, airspace_ok=None, battery_ok=None, weather_ok=None,
            status="not_checked", evidence=["drone_agent: no stored map of this day and place"],
            decision_reason="Places for a drone can only be searched in Mumbai, on a day with a stored map: 1 November to 31 December 2025 "
                            "or 1 November to 20 December 2026. Name one of these days.")
    plans = mission["plans"]
    return DroneResult(
        deploy=False, day_search=True, flight_plans=plans, haze_summary=None,
        **(flight_service.checks(plans, max(p["wind"]["speed_ms"] for p in plans), None) if plans else
           {**dict.fromkeys(("vlos_ok", "battery_ok", "weather_ok")), "airspace_ok": False if mission["closed"] else None}),
        status="recommended" if plans else "no_go" if mission["closed"] else "not_needed", decision_reason="\n".join(mission["lines"]),
        evidence=[f"drone_agent: {len(plans)} place(s) usually dirty, high that day and without a station reading"])


async def drone_agent(state: AgentState) -> AgentState:
    """Determine whether drone deployment is warranted and summarise flight plans."""
    if state.get("drone_asked") and not state.get("station_day"):
        return {**state, "drone_result": await _asked_day_drone(state)}
    compliance = state.get("compliance_result") or {}
    analysis = state.get("analysis_result") or {}
    forecast = state.get("forecast_result") or {}
    tool_results = state.get("tool_results", {})

    classification = compliance.get("classification", "advisory")
    anomalies = analysis.get("anomalies", [])
    wind_speed = forecast.get("wind_speed")

    # Check if drone deployment is warranted
    needs_drone = classification in ("investigation", "hazardous") and len(anomalies) > 0
    if not needs_drone:
        if day := state.get("station_day"):
            import asyncio

            from app.agent.tools import _bbox_parts

            return {**state, "drone_result": await asyncio.to_thread(
                _station_day_drone, day, _bbox_parts(state.get("bbox")), state.get("location", "this area"))}
        return {
            **state,
            "drone_result": DroneResult(
                deploy=False,
                flight_plans=[],
                haze_summary=None,
                vlos_ok=None, airspace_ok=None, battery_ok=None, weather_ok=None,  # not checked without a target
                status="not_checked" if compliance.get("cpcb_status") == "NOT ASSESSED" else "not_needed",
                decision_reason=("No area analysis in this request, so no inspection targets were looked for."
                                 if compliance.get("cpcb_status") == "NOT ASSESSED" else
                                 "No anomalies requiring physical inspection detected."),
                evidence=["drone_agent: classification=advisory, no anomalies warrant deployment"],
            ),
        }

    # Extract flight plans from the analysis/report data
    ar = tool_results.get("analysis", tool_results.get("report", {}))
    data = ar.get("data", {}) if isinstance(ar, dict) else {}
    flight_plans = data.get("flight_plans", [])
    checks = data.get("station_checks") or []
    check_lines = [f"{c['near']}: {c['station']} CPCB station is {c['km']} km away, "
                   + (f"measured {c['reading']:.0f} µg/m³ that day (our map: {c['model']:.0f})." if c["reading"] is not None else "check its reading first.")
                   for c in checks]
    if red := data.get("red_sites"):
        check_lines.append(f"No flight suggested, because it would come within 5 km of an airport, where only the Central Government can allow drones: {', '.join(red)}. Measure there from the ground.")
    if red and not flight_plans:
        return {
            **state,
            "drone_result": DroneResult(
                deploy=False, flight_plans=[], haze_summary=None,
                vlos_ok=None, airspace_ok=False, battery_ok=None, weather_ok=None, status="no_go",
                decision_reason="\n".join(check_lines), evidence=[f"drone_agent: {len(red)} site(s) in an airport's no-drone zone"],
            ),
        }
    if checks and not flight_plans:
        return {
            **state,
            "drone_result": DroneResult(
                deploy=False, flight_plans=[], haze_summary=None,
                vlos_ok=None, airspace_ok=None, battery_ok=None, weather_ok=None, status="not_needed",
                decision_reason="\n".join(["No drone needed: a CPCB station is close enough to check.", *check_lines]),
                evidence=[f"drone_agent: {len(checks)} site(s) verified at CPCB stations"],
            ),
        }

    # Haze data
    haze = data.get("haze")

    from app.services.flight_service import checks as flight_checks

    ok = flight_checks(flight_plans, wind_speed, haze)
    vlos_ok, airspace_ok, battery_ok, weather_ok = (ok[k] for k in ("vlos_ok", "airspace_ok", "battery_ok", "weather_ok"))

    # Build decision reason
    reasons = []
    if weather_ok is None:
        reasons.append("the wind speed is not known")
    elif not weather_ok:
        reasons.append(f"wind speed {wind_speed:.1f} m/s exceeds 10 m/s limit")
    if vlos_ok is False:
        reasons.append("heavy haze reduces visibility below VLOS minimum")
    if not flight_plans:
        reasons.append("no flight plan could be made for the targets")
    if airspace_ok is False:
        reasons.append("one or more flights come within 8 km of an airport's edge: air traffic control must allow them")
    if battery_ok is False:
        reasons.append("insufficient battery for round trip at one or more targets")

    deploy = bool(weather_ok and airspace_ok and battery_ok and vlos_ok is not False)
    if not deploy and not reasons:
        reasons.append("wind, battery or airspace could not be checked")
    decision = "GO" if deploy else "NO-GO"

    if deploy:
        decision_reason = (
            f"Drone deployment **RECOMMENDED** ({decision}). "
            f"{len(flight_plans)} flight plan(s) generated for {len(flight_plans) or len(anomalies)} anomalous site(s). "
            f"Wind {wind_speed:.1f} m/s (below 10 m/s limit), {'visibility suitable for VLOS' if vlos_ok else 'visibility not measured, check it on site'}."
        )
    else:
        decision_reason = (
            f"Drone deployment **NOT RECOMMENDED** ({decision}): {'; '.join(reasons)}. "
            f"Resolve conditions before dispatch."
        )
    decision_reason = "\n".join([decision_reason, *check_lines])

    evidence = [
        f"drone_agent: deploy={deploy}, decision={decision}",
        f"drone_agent: flight_plans={len(flight_plans)}",
        f"drone_agent: vlos={vlos_ok}, airspace={airspace_ok}, battery={battery_ok}, weather={weather_ok}",
    ]
    if reasons:
        evidence.append(f"drone_agent: no-go reasons={reasons}")

    return {
        **state,
        "drone_result": DroneResult(
            deploy=deploy,
            flight_plans=flight_plans,
            haze_summary=haze,
            vlos_ok=vlos_ok,
            airspace_ok=airspace_ok,
            battery_ok=battery_ok,
            weather_ok=weather_ok,
            status="go" if deploy else "no_go",
            decision_reason=decision_reason,
            evidence=evidence,
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. REPORT AGENT
# ─────────────────────────────────────────────────────────────────────────────

async def report_agent(state: AgentState) -> AgentState:
    """Determine if a report should be auto-generated and summarise the outcome."""
    compliance = state.get("compliance_result") or {}
    tool_results = state.get("tool_results", {})
    intent = state.get("intent", "")
    requested_tasks = state.get("requested_tasks", [])

    classification = compliance.get("classification", "advisory")

    # Auto-generate report for hazardous events or explicit requests
    should_generate = (
        classification == "hazardous"
        or intent == "report"
        or "report" in requested_tasks
    )

    # Check if report was already generated by tools
    report_raw = tool_results.get("report", {})
    already_generated = isinstance(report_raw, dict) and report_raw.get("status") == "success"

    if not should_generate and not already_generated:
        return {
            **state,
            "report_result": ReportResult(
                generated=False,
                pdf_url=None,
                report_type="none",
                language=state.get("language", "en"),
                summary="No report generated — conditions within normal parameters.",
                evidence=[f"report_agent: no report trigger (classification={classification}, no explicit request)"],
            ),
        }

    # If report was already run by tools, just summarise
    if already_generated:
        data = report_raw.get("data", {})
        report_type = "regulatory_audit"
        summary = (
            f"PDF regulatory report generated for **{state.get('location', 'study area')}**. "
            f"Classification: **{classification.upper()}**. "
            f"Report includes hotspot analysis, CPCB/WHO compliance, forecast, "
            f"anomaly investigation, drone pre-inspection plans, and recommendations."
        )
    elif should_generate and not already_generated:
        # Auto-trigger report generation
        try:
            from app.agent.tools import run_report
            report_raw = await run_report(state)
            if report_raw.get("status") == "success":
                # Update tool results
                updated_results = dict(state.get("tool_results", {}))
                updated_results["report"] = report_raw
                state = {**state, "tool_results": updated_results}
                already_generated = True
        except Exception:
            log.exception("Auto-report generation failed")

        report_type = "auto_generated_hazardous"
        if already_generated:
            summary = (
                f"⚠️ **Automatic report generated** due to {classification.upper()} classification. "
                f"PDF includes full regulatory documentation for {state.get('location', 'the area')}."
            )
        else:
            summary = (
                f"Report generation was triggered (classification: {classification}) "
                f"but could not be completed. Check backend logs."
            )
    else:
        report_type = "none"
        summary = "No report generated."

    evidence = [
        f"report_agent: generated={already_generated}",
        f"report_agent: type={report_type}",
        f"report_agent: trigger={'auto' if classification == 'hazardous' else 'explicit'}",
    ]

    return {
        **state,
        "report_result": ReportResult(
            generated=already_generated,
            pdf_url=None,
            report_type=report_type,
            language=state.get("language", "en"),
            summary=summary,
            evidence=evidence,
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 6. ENSEMBLE CONFIDENCE NODE
# ─────────────────────────────────────────────────────────────────────────────

async def ensemble_confidence_node(state: AgentState) -> AgentState:
    """Reports the measured accuracy and spread of the ensemble that made the map (nothing for a map made without it)."""
    ensemble = None
    for source in ("analysis", "report"):
        data = state.get("tool_results", {}).get(source, {}).get("data", {})
        if isinstance(data, dict):
            ensemble = ensemble or (data.get("model") or {}).get("ensemble")
    if not ensemble:
        return {**state, "ensemble_result": EnsembleConfidenceResult()}
    return {
        **state,
        "ensemble_result": EnsembleConfidenceResult(
            **ensemble,
            evidence=[f"ensemble_node: held_out_r2={ensemble['r2']}",
                      f"ensemble_node: model_spread={ensemble['spread_pct']}%"],
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 7. XAI AGENT (SHAP Explainability)
# ─────────────────────────────────────────────────────────────────────────────

async def xai_agent(state: AgentState) -> AgentState:
    """Explains the main hotspot of the NO2 map with the SHAP drivers in the area analysis.

    Without them (another pollutant, or no stored map) it says so in the evidence and gives no drivers."""
    from ml_engine.xai import generate_waterfall_chart_base64
    from ml_engine.xai.surface_shap import summary

    pollutant = (state.get("pollutant") or "no2").lower()
    tool_results = state.get("tool_results", {})
    drivers = None
    for source in ("analysis", "report"):
        data = tool_results.get(source, {}).get("data", {})
        if isinstance(data, dict) and data.get("drivers"):
            drivers = data["drivers"]
            break
    if pollutant != "no2" or not drivers or not drivers["hotspots"]:
        return {**state, "xai_result": XAIResult(
            pollutant=pollutant, model_used="none",
            evidence=[f"xai_agent: pollutant={pollutant}", "xai_agent: no explained map for this request"])}

    top = drivers["hotspots"][0]
    model_name = "XGBoost ground-level NO2 model"
    return {
        **state,
        "xai_result": XAIResult(
            executive_summary=summary(top, drivers["base_value"]),
            detailed_narrative="These are exact SHAP values of the model that made this map. They show what the model "
                               "relied on, not measured emission shares.",
            top_contributors=[{"feature": d["key"], "feature_label": d["label"], "shap_value": d["shap"],
                               "percentage": d["percentage"],
                               "direction": "increases_no2" if d["shap"] > 0 else "reduces_no2"} for d in top["drivers"]],
            waterfall_chart_url=generate_waterfall_chart_base64(
                base_value=drivers["base_value"], shap_values=[d["shap"] for d in top["drivers"]],
                feature_names=[d["label"] for d in top["drivers"]], title=f"SHAP drivers near {top['near']}"),
            base_value=drivers["base_value"],
            predicted_value=top["value"],
            evidence=[
                f"xai_agent: pollutant={pollutant}",
                f"xai_agent: model_used={model_name}",
                f"xai_agent: top_driver={top['drivers'][0]['label']} ({top['drivers'][0]['shap']:+.1f} ug/m3)",
                f"xai_agent: base_value={drivers['base_value']:.1f} ug/m3",
            ],
            pollutant=pollutant,
            model_used=model_name,
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 8. SIMULATOR AGENT (What-If Scenarios)
# ─────────────────────────────────────────────────────────────────────────────

SECTOR_WORDS = {"traffic": ("truck", "traffic", "vehicle", "cars", "ट्रैफिक", "ट्रॅफिक", "ट्रक", "यातायात", "गाड़", "वाहतूक", "वाहन"),
                "industrial": ("industr", "factor", "उद्योग", "कारखान"), "power_plant": ("power", "बिजलीघर", "वीज"),
                "construction": ("construction", "निर्माण", "बांधकाम")}


_PERCENT = re.compile(r"(\d{1,3})\s*(?:%|per\s?cent|प्रतिशत|टक्के)")
# a new part of the sentence; "not", "keep" and "except" open one too: "cut traffic by 30% not industry"
_PARTS = re.compile(r",|;|\band\b|\bbut\b|\bor\b|\bwhile\b|\bplus\b|\sऔर\s|\sया\s|\sलेकिन\s|\sआणि\s|\sकिंवा\s|\sपण\s|\sव\s|\b(?=(?:not|except|without|keep\w*|leav\w*)\b)")
_UNTOUCHED = re.compile(r"\bnot\b(?! (?:only|just)\b)|n't\b|\b(?:except|without|keep\w*|leav\w*|same|stays?|unchanged|constant|untouched)\b|नहीं|नाही|नको")
_TO_PERCENT = re.compile(r"\bto (?:about |only )?\d{1,3}\s*(?:%|per\s?cent)")  # "to 70%" and "20 to 30%": not the size of one cut
_MORE, _LESS = ("increas", "more ", "rise", "grow", "बढ़", "वाढ"), ("cut", "reduc", "less", "fewer", "lower", "drop", "घटा", "कम", "कमी")


def _percent_per_sector(query: str) -> dict[str, tuple[int, bool]]:
    """{sector: (percent, more)}; each percentage goes to the sectors of its own part of the sentence."""
    parts = []
    for part in _PARTS.split(query):
        sectors = [s for s, words in SECTOR_WORDS.items() if any(w in part for w in words)]
        percent = _PERCENT.search(part)
        if not percent and _UNTOUCHED.search(part):  # "but not industry"
            continue
        more = True if any(w in part for w in _MORE) else False if any(w in part for w in _LESS) else None
        parts.append((sectors, int(percent[1]) if percent else None, more, part))
    # "traffic and industry by 30%" takes the next number, "30% less traffic and industry" the one before
    both = next((p for p in parts if p[0] and p[1] is not None), None)
    after = both and _PERCENT.search(both[3]).start() < min(both[3].find(w) for s in both[0] for w in SECTOR_WORDS[s] if w in both[3])
    found, more = {}, False
    for i, (sectors, percent, direction, _) in enumerate(parts):
        more = more if direction is None else direction
        if percent is None:
            nearby = [p[1] for p in (parts[:i][::-1] + parts[i:] if after else parts[i:] + parts[:i][::-1])]
            percent = next((p for p in nearby if p is not None), None)
        found.update({s: (percent, more) for s in sectors if percent is not None})
    return found


def cut_unclear(query: str) -> bool:
    """Whether a named percentage could be read as another change than the one meant: "increase buses so traffic drops 15%", "traffic to 70%"."""
    if any(not 0 < int(m[1]) <= 100 for m in _PERCENT.finditer(query)) and any(w in query for words in SECTOR_WORDS.values() for w in words):
        return True
    return any(_PERCENT.search(p) and any(w in p for words in SECTOR_WORDS.values() for w in words)
               and (_TO_PERCENT.search(p) or (any(w in p for w in _MORE) and any(w in p for w in _LESS))) for p in _PARTS.split(query))


def asked_cut(query: str):
    """The cuts the user names ("30% fewer trucks and 20% less industry") as a scenario; None without a percentage and a sector."""
    from ml_engine.simulator.scenarios import SimulationScenario

    cuts = _percent_per_sector(query)
    if not cuts or any(not 0 < p <= 100 for p, _ in cuts.values()):
        return None
    groups: dict[tuple[int, bool], list[str]] = {}
    for sector, cut in cuts.items():
        groups.setdefault(cut, []).append(sector.replace("_", " "))
    name = ", ".join(f"{'+' if more else '-'}{p}% {', '.join(sectors)}" for (p, more), sectors in groups.items())
    return SimulationScenario(name=name, **{f"{s}_emission_factor": round(1 + p / 100 * (1 if more else -1), 2) for s, (p, more) in cuts.items()})


_WHAT_IF = re.compile(r"what[\s-]*if|simulat|scenario|curfew|shut ?down|\bban\b|suppose|intervention|policy|if we (?:stop|cut|reduce|close|shut)|अगर|यदि|जर\s")


async def simulator_agent(state: AgentState) -> AgentState:
    """Applies the scenario the user asks about to the stored ground-level NO2 map (same code as the simulator page).

    Another pollutant, or an area and day without a stored map, gives no simulation."""
    import asyncio

    from app.models.simulator import SimulatorRunRequest
    from app.services.simulator_service import simulate
    from ml_engine.simulator import PRESET_SCENARIOS

    pollutant = (state.get("pollutant") or "no2").lower()
    if pollutant != "no2":
        return {**state, "simulator_result": SimulatorResult(evidence=[f"simulator_agent: no simulator for {pollutant}"])}

    user_query = state.get("user_query", "").lower()
    cut = asked_cut(user_query)
    if not cut and not _WHAT_IF.search(user_query) and not _WHAT_IF.search(indic.to_english(user_query).lower()):  # it used to add a traffic curfew nobody asked about to every answer
        return {**state, "simulator_result": SimulatorResult(evidence=["simulator_agent: no scenario asked for"])}
    preset = "traffic_curfew"
    if "industrial" in user_query or "factory" in user_query or "power" in user_query:
        preset = "industrial_shutdown"
    elif "rain" in user_query or "monsoon" in user_query or "wash" in user_query:
        preset = "monsoon_washout"
    elif "inversion" in user_query or "winter" in user_query or "stagnant" in user_query:
        preset = "thermal_inversion"
    scenario = cut or PRESET_SCENARIOS[preset]

    # The area and day of the analysis the answer is about (a day without weather data moves back)
    facts = {}
    for source in ("analysis", "report"):
        data = state.get("tool_results", {}).get(source, {}).get("data", {})
        if isinstance(data, dict) and data.get("area"):
            facts = data
            break
    bbox = facts["area"]["bbox"] if facts else state.get("bbox")
    date = facts.get("date") or state.get("observation_date")
    if not bbox or not date:
        return {**state, "simulator_result": SimulatorResult(evidence=["simulator_agent: no area and date to simulate"])}

    params = {k: v for k, v in scenario.to_dict().items()
              if k in SimulatorRunRequest.model_fields and k != "node_overrides"}  # presets change no single facility
    request = {**params, "region_name": state.get("location") or "Study area", "observation_date": date,
               "bbox": bbox if isinstance(bbox, str) else ",".join(str(v) for v in bbox)}
    out = await asyncio.to_thread(simulate, SimulatorRunRequest(**request))
    if out["status"] != "success":
        return {**state, "simulator_result": SimulatorResult(evidence=[f"simulator_agent: {out['message']}"])}

    impact = out["impact"]
    return {
        **state,
        "simulator_result": SimulatorResult(
            scenario_name=scenario.name,
            request=request,
            estimated=out["estimated"],
            impact=impact,
            executive_summary=impact["executive_summary"],
            policy_recommendation=impact["policy_recommendation"].replace("**", ""),
            evidence=[
                f"simulator_agent: scenario={scenario.name}",
                f"simulator_agent: map_date={date}",
                f"simulator_agent: peak_change={impact['peak_no2_change_pct']:+.1f}%",
            ],
        ),
    }

