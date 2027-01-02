"""Agent conversation state — the single shared TypedDict that flows through every node.

Extended for the multi-agent environmental intelligence system: each specialist writes
its findings into dedicated state slots, and the mission controller reads them all to
produce a unified response with explainability evidence.

Pollutant identity (``pollutant``, ``measurement_type``, ``data_source``,
``model_capability``, ``pollutant_units``) is propagated through every node so that
no specialist can silently fall back to NO₂ when a different pollutant is selected.
"""

from __future__ import annotations

from typing import Any, Literal, TypedDict


# ── Specialist result containers ──────────────────────────────────────────────

class AnomalyResult(TypedDict, total=False):
    """Output of the Analysis Agent."""
    hotspots: list[dict[str, Any]]
    anomalies: list[dict[str, Any]]
    summary: str                              # human-readable explanation
    severity: Literal["normal", "elevated", "critical", "hazardous"]
    affected_area_km2: float
    population_exposed: int | None
    sources: list[str]                        # e.g. ["traffic", "power_plant"]
    evidence: list[str]                       # explainability citations


class ForecastResult(TypedDict, total=False):
    """Output of the Forecast Agent."""
    horizons: list[dict[str, Any]]
    alerts: list[dict[str, Any]]
    wind_speed: float | None
    wind_from_deg: float | None
    movement_summary: str                     # concise plume movement narrative
    trend_direction: Literal["rising", "falling", "stable", "unknown"]
    evidence: list[str]
    model_capability: str                     # "production" | "experimental" | "unsupported"
    pollutant: str


class ComplianceResult(TypedDict, total=False):
    """Output of the Compliance Agent."""
    classification: Literal["advisory", "investigation", "hazardous"]
    cpcb_status: str
    who_status: str
    exceedance_pct: float | None
    recommended_actions: list[str]
    regulatory_summary: str
    evidence: list[str]
    measurement_type_warning: str | None      # set when column data bypasses surface check
    averaging_period: str
    standard_name: str


class DroneResult(TypedDict, total=False):
    """Output of the Drone Mission Agent."""
    day_search: bool                          # places were searched on the day's stored map, because the user asked
    deploy: bool
    flight_plans: list[dict[str, Any]]
    haze_summary: dict[str, Any] | None
    vlos_ok: bool | None                    # None: not checked
    airspace_ok: bool | None
    battery_ok: bool | None
    weather_ok: bool | None
    status: str                             # go | no_go | not_needed | permission | check_visibility | not_checked
    decision_reason: str
    evidence: list[str]
    pollutant: str
    sensor_supported: bool                    # whether the drone can measure this pollutant


class ReportResult(TypedDict, total=False):
    """Output of the Report Agent."""
    generated: bool
    pdf_url: str | None
    report_type: str
    language: str
    summary: str
    evidence: list[str]
    pollutant: str
    measurement_type: str
    data_sources: list[str]
    model_version: str | None
    limitations: list[str]


class XAIResult(TypedDict, total=False):
    """Output of the XAI Agent (SHAP Explainability)."""
    executive_summary: str                    # "Road density contributed 41%, low wind speed contributed 28%..."
    detailed_narrative: str
    top_contributors: list[dict[str, Any]]   # [{feature, percentage, direction, shap_value}]
    waterfall_chart_url: str                  # Base64 data URL
    bar_chart_url: str                        # Base64 data URL
    base_value: float
    predicted_value: float
    confidence: float
    evidence: list[str]
    pollutant: str
    model_used: str


class SimulatorResult(TypedDict, total=False):
    """Output of the Simulator Agent (What-If Scenarios); only ``evidence`` when there is no map to simulate."""
    scenario_name: str
    request: dict[str, Any]                   # the simulator request that gave ``impact``; the card re-runs it
    estimated: bool                           # cloudy day: the map is the model's gap-filled estimate
    impact: dict[str, Any]
    executive_summary: str
    policy_recommendation: str
    evidence: list[str]


class EnsembleConfidenceResult(TypedDict, total=False):
    """Output of the Ensemble Node: the measured figures of the downscaling ensemble behind the map; empty without one."""
    weights: dict[str, float]                 # {"xgboost": 0.5, "random_forest": 0.3, "lightgbm": 0.2}
    r2: float                                 # ensemble on held-out days
    model_r2: dict[str, float]                # each model alone on the same days
    spread_pct: float                         # how far the models differ on the map's day, % of the mean
    evidence: list[str]


class MissionBrief(TypedDict, total=False):
    """Unified output of the Mission Controller — the final intelligence product."""
    risk_level: Literal["low", "moderate", "high", "critical", "unknown"]
    status_label: str
    headline: str                             # one-line summary
    situation: str                            # detailed situation report
    actions_taken: list[str]                  # what the system did autonomously
    recommended_actions: list[str]            # what humans should do next
    evidence_chain: list[str]                 # full explainability trail
    artifacts: list[dict[str, Any]]
    pollutant: str
    measurement_type: str
    data_source: str
    limitations: list[str]


# ── Main agent state ──────────────────────────────────────────────────────────

class AgentState(TypedDict, total=False):
    """Persistent state across every LangGraph node invocation.

    Fields marked ``total=False`` are optional: the graph starts with only ``user_query``
    and gradually fills the rest.

    Pollutant identity fields
    -------------------------
    ``pollutant``         : key from POLLUTANT_REGISTRY (e.g. "no2", "pm25")
    ``measurement_type``  : "satellite_column" | "surface_concentration" | "ground_station" | etc.
    ``data_source``       : human-readable data source description
    ``model_capability``  : "production" | "validated_cv" | "experimental" | "unsupported"
    ``pollutant_units``   : native units of the input data (e.g. "µmol/m²", "µg/m³")

    These are set by parse_intent / execute_tools and must be preserved through every
    node. The mission controller validates they are present before passing to specialists.
    """

    # ── Input ──────────────────────────────────────────────────────────────
    user_query: str                       # raw text from the chat or form submission
    session_id: str                       # links a conversation thread
    uploaded_file: dict[str, Any] | None  # parsed DOCX metadata if uploaded

    # ── Extracted / validated parameters ───────────────────────────────────
    organization: str
    role: str
    audience: str                        # who reads the answer: general | researcher | officer
    location: str
    bbox: str                             # "west,south,east,north"
    observation_date: str                 # YYYY-MM-DD
    place_assumed: bool                   # no place was named: Mumbai is used
    last_query: str                       # the question before, with its follow-up words filled in
    last_places: list[str]                # the last two neighbourhoods named, for "which of the two is worse"
    last_cut: str                         # the last what-if, as "cut traffic by {percent}%"
    date_assumed: bool                    # no day was named: the latest clear stored day is used
    date_moved: bool                      # no map of the named day: ``observation_date`` is the stored day used instead
    forecast_duration: int                # hours (3 | 6 | 12 | 24)
    requested_tasks: list[str]            # e.g. ["downscale", "forecast", "report"]
    drone_asked: bool                     # the question is about drones: the answer leads with where one is needed
    case_asked: bool                      # a case file for one neighbourhood
    sources_asked: bool                   # a report about what adds NO2, not about the whole area
    additional_notes: str
    language: Literal["en", "hi", "mr"]

    # ── Pollutant identity (must propagate through all nodes) ───────────────
    pollutant: str                        # e.g. "no2", "pm25", "so2" — from POLLUTANT_REGISTRY
    measurement_type: str                 # "satellite_column" | "surface_concentration" | etc.
    data_source: str                      # human-readable source description
    model_capability: str                 # "production" | "validated_cv" | "experimental" | "unsupported"
    pollutant_units: str                  # native input units (e.g. "µmol/m²", "µg/m³")
    dataset_id: str | None               # bundled dataset identifier if applicable

    # ── Routing ────────────────────────────────────────────────────────────
    intent: str                           # parsed intent name
    missing_fields: list[str]             # fields the validator still needs
    follow_up_question: str               # question to ask user for missing info

    # ── Tool execution (legacy — still used for backward compatibility) ────
    tool_results: dict[str, Any]          # tool_name → result payload
    executed_tools: list[str]             # ordered list of tool names that ran
    artifacts: list[dict[str, str]]       # [{type: "map" | "report" | "forecast", url: ...}]
    current_tool: str                     # which tool is executing right now

    # ── Multi-agent specialist results ─────────────────────────────────────
    station_day: dict[str, Any] | None    # last 24 h at the CPCB stations (live questions), see station_forecast_service.last_day
    analysis_result: AnomalyResult | None
    forecast_result: ForecastResult | None
    compliance_result: ComplianceResult | None
    drone_result: DroneResult | None
    report_result: ReportResult | None
    xai_result: XAIResult | None
    simulator_result: SimulatorResult | None
    ensemble_result: EnsembleConfidenceResult | None
    mission_brief: MissionBrief | None

    # ── Mission controller ─────────────────────────────────────────────────
    active_specialists: list[str]         # which specialist agents were invoked
    next_action: str | None               # orchestrator's decision on what to do next
    autonomous_triggers: list[str]        # events that fired (e.g. "cpcb_exceedance")
    mission_cards: list[dict[str, Any]]   # rendered cards for the frontend

    # ── Output ─────────────────────────────────────────────────────────────
    response: str                         # final human-readable answer
    status: str                           # "thinking" | "executing" | "done" | "need_info"

    # ── Conversation memory (session-only) ─────────────────────────────────
    history: list[dict[str, str]]         # [{role: "user"|"assistant", content: ...}]
