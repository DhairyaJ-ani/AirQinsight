"""LangChain tool wrappers around existing FastAPI endpoint logic.

Each tool calls the underlying *service* function directly (same code the endpoint uses)
so we never duplicate business logic — we just skip the HTTP layer.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pandas as pd
from fastapi import HTTPException

from app.agent.state import AgentState

log = logging.getLogger("agent.tools")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _supabase():
    from app.core.config import get_supabase
    return get_supabase()


def _demo_user() -> dict:
    """Agent tool calls run as the demo user (server-side, no browser token)."""
    return {
        "id": "00000000-0000-0000-0000-000000000000",
        "email": "agent@airqinsight.local",
        "full_name": "AirQ Agent",
        "role": "NORMAL_USER",
        "is_blocked": False,
    }




def _bbox_parts(bbox_str: Any) -> tuple[float, float, float, float]:
    """(west, south, east, north) of a comma-separated box; ValueError when it is not one.

    An unreadable box used to become a park in Mumbai, so the answer was about the wrong place without saying so."""
    try:
        west, south, east, north = (float(v) for v in str(bbox_str).split(","))
    except ValueError:
        raise ValueError(f"Not a valid area: {bbox_str!r} (expected west,south,east,north)") from None
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError(f"Not a valid area: {bbox_str!r} (expected west,south,east,north)")
    return west, south, east, north


# ── Tool implementations ─────────────────────────────────────────────────────

def _stored_picture(state: AgentState) -> dict[str, str]:
    """Links to the picture and the file of a stored day's map, around the neighbourhood when one is named."""
    from app.agent import places

    day, spot = state["observation_date"][:10], places.PLACES.get(state.get("location", ""))
    near = f"&lat={spot[0]}&lon={spot[1]}" if spot else ""
    return {"image_url": f"/api/v1/evidence/map?date={day}{near}", "geotiff_url": f"/api/v1/evidence/geotiff?date={day}"}


async def run_downscale(state: AgentState) -> dict[str, Any]:
    """The stored 250 m NO₂ map of the day. The chat starts no new maps: that is what the map page is for."""
    from app.services import upload_data

    if upload_data.covers(_bbox_parts(state.get("bbox"))) and (state.get("observation_date") or "")[:10] in upload_data.available_dates():
        return {"status": "success", "type": "map", "data": {"stored": True, **_stored_picture(state)}}
    return {"status": "error", "error": "no stored map"}


async def run_forecast(state: AgentState) -> dict[str, Any]:
    """24-hour physics forecast from the area's ground-level map of a past day (the stored maps the analysis uses)."""
    from app.agent.validators import live_city
    from app.services import reports_service
    from ml_engine.service import cached_runs

    if live_city(state):  # forecast_agent answers with the live station forecast instead
        return {"status": "skipped"}
    box = _bbox_parts(state.get("bbox"))
    bbox = ",".join(str(v) for v in box)
    date = state.get("observation_date", "")
    location = state.get("location", "Region")

    try:
        try:
            facts = await reports_service.analyse_area(location, bbox, date, city=location)
        except HTTPException:
            if not cached_runs(box, pd.Timestamp(date[:10])):
                raise
            facts = await reports_service.analyse_area(location, bbox, date)  # a stored map of this smaller box
        return {
            "status": "success",
            "type": "forecast",
            "data": {**facts["forecast"], "map_date": facts["date"], "requested_date": date[:10],
                     "map_bbox": facts["area"]["bbox"]},
        }
    except Exception as exc:  # noqa: BLE001
        log.error("Forecast tool error: %s", exc)
        return {"status": "error", "error": str(exc)}


async def run_report(state: AgentState) -> dict[str, Any]:
    """Call the reports service to generate a PDF report."""
    from app.services import reports_service

    bbox_tuple = _bbox_parts(state.get("bbox"))
    bbox = f"{bbox_tuple[0]},{bbox_tuple[1]},{bbox_tuple[2]},{bbox_tuple[3]}"
    end_date = state.get("observation_date", "")
    location = state.get("location", "Region")
    language = state.get("language", "en")

    try:
        # Use the analysis endpoint (returns JSON, not streaming PDF)
        result = await reports_service.analyse_area(
            location, bbox, end_date, language=language, city=location,
        )
        return {
            "status": "success",
            "type": "report",
            "data": result,
            "message": f"Report analysis complete for {location}. PDF can be downloaded from the Reports panel.",
        }
    except Exception as exc:  # noqa: BLE001
        log.error("Report tool error: %s", exc)
        return {"status": "error", "error": str(exc)}


async def run_hotspot(state: AgentState) -> dict[str, Any]:
    """Call the analyze service for pollution source attribution."""
    from app.services import analyze_service

    lat = state.get("lat")
    lon = state.get("lon")
    if not (lat and lon):
        parts = _bbox_parts(state.get("bbox"))
        lat = (parts[1] + parts[3]) / 2
        lon = (parts[0] + parts[2]) / 2

    try:
        result = await analyze_service.pinpoint_sources(
            _supabase(), _demo_user()["id"], float(lat), float(lon), radius_km=5.0
        )
        return {
            "status": "success",
            "type": "hotspot",
            "data": result.model_dump() if hasattr(result, "model_dump") else dict(result),
        }
    except Exception as exc:  # noqa: BLE001
        log.error("Hotspot tool error: %s", exc)
        return {"status": "error", "error": str(exc)}


async def run_analysis(state: AgentState) -> dict[str, Any]:
    """Run area analysis vs regulatory standards."""
    from app.services import reports_service

    bbox_tuple = _bbox_parts(state.get("bbox"))
    bbox = f"{bbox_tuple[0]},{bbox_tuple[1]},{bbox_tuple[2]},{bbox_tuple[3]}"
    end_date = state.get("observation_date", "")
    location = state.get("location", "Region")
    language = state.get("language", "en")

    try:
        result = await reports_service.analyse_area(
            location, bbox, end_date, language=language, city=location,
        )
        return {
            "status": "success",
            "type": "analysis",
            "data": result,
        }
    except Exception as exc:  # noqa: BLE001
        log.error("Analysis tool error: %s", exc)
        return {"status": "error", "error": str(exc)}


# ── Tool router (the LangGraph node) ─────────────────────────────────────────

TOOL_MAP = {
    "downscale": run_downscale,
    "forecast":  run_forecast,
    "report":    run_report,
    "hotspot":   run_hotspot,
    "analysis":  run_analysis,
}


async def execute_tools(state: AgentState) -> AgentState:
    """LangGraph node: run the appropriate tool(s) based on requested_tasks."""
    tasks = state.get("requested_tasks", [])
    if not tasks:
        intent = state.get("intent", "")
        tasks = [intent] if intent in TOOL_MAP else []

    tool_results: dict[str, Any] = dict(state.get("tool_results", {}))
    executed: list[str] = list(state.get("executed_tools", []))
    artifacts: list[dict[str, str]] = list(state.get("artifacts", []))

    known = [t for t in dict.fromkeys(tasks) if t in TOOL_MAP]
    # Side by side: they do not depend on each other. One failing tool must not lose the others' results.
    outcomes = await asyncio.gather(*(TOOL_MAP[t](state) for t in known), return_exceptions=True)
    for task_name, result in zip(known, outcomes):
        if isinstance(result, Exception):
            log.error("Tool %s failed: %s", task_name, result)
            result = {"status": "error", "error": str(result)}
        tool_results[task_name] = result
        executed.append(task_name)

        if result.get("status") == "success":
            artifact: dict[str, Any] = {
                "type": result.get("type", task_name),
                "location": state.get("location", "Region"),
                "date": state.get("observation_date", ""),
                "bbox": state.get("bbox", ""),
            }
            if state.get("drone_asked"):
                artifact["focus"] = "drone"  # its PDF is about the flights
            elif state.get("sources_asked"):
                artifact["focus"] = "sources"
            data = result.get("data", {})
            if state.get("case_asked"):
                artifact["focus"] = "case"
                data = {**data, **_stored_picture(state)}
            if isinstance(data, dict):
                artifact["data"] = data
                for url_key in ("grid_url", "netcdf_url", "geotiff_url"):
                    if url_key in data:
                        artifact["url"] = data[url_key]
                        break
            artifacts.append(artifact)

    # The answer, the limits and the drone search must be about the day of the map, not a day that has none
    asked = (state.get("observation_date") or "")[:10]
    used = next((d for t in ("analysis", "report") if tool_results.get(t, {}).get("status") == "success"
                 and (d := (tool_results[t].get("data") or {}).get("date"))), asked)
    if asked and used != asked:
        state = {**state, "observation_date": used, "date_moved": True}
        artifacts = [{**a, "date": used} if a["type"] in ("analysis", "report") else a for a in artifacts]

    return {
        **state,
        "tool_results": tool_results,
        "executed_tools": executed,
        "artifacts": artifacts,
        "status": "done",
    }
