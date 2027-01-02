"""Validators — check that required fields for each tool are present."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from app.agent.state import AgentState
from app.agent.translations import translate

# Which fields each intent requires before we can call the tool
REQUIRED_FIELDS: dict[str, list[str]] = {
    "downscale":  ["bbox", "observation_date"],
    "forecast":   ["bbox", "observation_date"],
    "report":     ["bbox", "observation_date", "location"],
    "hotspot":    ["bbox"],
    "analysis":   ["bbox", "observation_date", "location"],
}

# Human-readable names for follow-up questions
FIELD_LABELS: dict[str, str] = {
    "bbox": "bounding box (or city/region name)",
    "observation_date": "observation date (YYYY-MM-DD)",
    "location": "location or region name",
    "lat": "latitude",
    "lon": "longitude",
    "forecast_duration": "forecast duration in hours",
}


def _yesterday() -> str:
    return (datetime.now(UTC) - timedelta(days=1)).strftime("%Y-%m-%d")


def live_city(state: AgentState) -> str | None:
    """The city whose live station forecast answers a forecast question; None for a past day or a
    place without one."""
    from app.agent.parser import _detect_date
    from app.agent.tools import _bbox_parts
    from app.services.station_forecast_service import covered_city

    asked = _detect_date(state.get("user_query", ""))  # not the session's date, which may be an earlier question's
    past = asked and asked < _yesterday()
    if past or not state.get("bbox"):
        return None
    west, south, east, north = _bbox_parts(state["bbox"])
    return covered_city((south + north) / 2, (west + east) / 2)


def validate_fields(state: AgentState) -> AgentState:
    """LangGraph node: check all required fields are present for the detected intent.

    Populates ``missing_fields`` so the router can decide whether to ask a follow-up
    or proceed to tool execution.
    """
    intent = state.get("intent", "general_question")

    # Clean any invalid placeholder bbox left from templates
    bbox_val = state.get("bbox")
    if bbox_val and ("____" in str(bbox_val) or "Min Lon" in str(bbox_val)):
        state["bbox"] = ""

    # If bbox is missing but location is known, try to auto-resolve from CITY_BBOXES
    if not state.get("bbox") and state.get("location"):
        from app.agent.parser import CITY_BBOXES
        loc_lower = state["location"].lower()
        for city, meta in CITY_BBOXES.items():
            if city in loc_lower or loc_lower in city:
                state["bbox"] = meta["bbox"]
                if "lat" not in state:
                    state["lat"] = meta["lat"]
                if "lon" not in state:
                    state["lon"] = meta["lon"]
                break

    from app.agent.places import PLACES
    from app.services import upload_data

    in_mumbai = state.get("location") in ("Mumbai", *PLACES)
    if intent == "hotspot" and in_mumbai:  # the stored day's analysis lists them
        intent = "analysis"
        state = {**state, "intent": intent, "requested_tasks": ["analysis"]}
    assumed = False
    if in_mumbai and intent in ("analysis", "downscale", "report") and not state.get("observation_date") \
            and (day := upload_data.default_date()):
        state, assumed = {**state, "observation_date": day}, True  # the answer says so

    if in_mumbai and intent in ("analysis", "downscale", "report"):  # whatever way the day came in: the engine would use the nearest stored one
        from app.agent.checks import missing_day

        if text := missing_day((state.get("observation_date") or "")[:10], state.get("language", "en")):
            return {**state, "missing_fields": ["observation_date"], "date_assumed": False, "status": "need_info", "follow_up_question": text, "response": text}

    tasks = state.get("requested_tasks") or [] if intent == "multi_task" else [intent]
    live = "forecast" in tasks and live_city(state)  # starts from the latest readings, so it needs no date
    required = list(dict.fromkeys(f for t in tasks for f in REQUIRED_FIELDS.get(t, [])
                                  if not (live and t == "forecast" and f == "observation_date")))
    missing = [f for f in required if not state.get(f)]  # type: ignore[arg-type]
    too_recent = "forecast" in tasks and not live and (state.get("observation_date") or "") >= _yesterday()
    if too_recent:
        missing = [*missing, "observation_date"]  # the satellite map of today or later does not exist yet

    updates: dict = {"missing_fields": missing, "date_assumed": assumed}

    if missing:
        labels = [FIELD_LABELS.get(f, f) for f in missing]
        updates["status"] = "need_info"
        question = (
            f"To proceed with **{intent}**, I still need: {', '.join(labels)}. "
            "Could you provide those details?"
        )
        if too_recent:
            question = ("Live forecasts are only available for **Mumbai** and **Delhi**. For other places I need a past "
                        "date with a satellite map. Which date (YYYY-MM-DD) should I use?")
        question = translate(question, state.get("language", "en"))
        updates["follow_up_question"] = question
        updates["response"] = question
    else:
        updates["status"] = "executing"

    return {**state, **updates}
