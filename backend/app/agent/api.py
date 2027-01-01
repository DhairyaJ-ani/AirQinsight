"""Agent API router — POST /api/v1/agent/chat (+ DOCX upload)."""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

try:
    from app.agent.graph import run_agent
except ImportError:
    run_agent = None
from app.agent import suggest
from app.dependencies import get_current_user

log = logging.getLogger("agent.api")

router = APIRouter()


# ── Request / Response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None
    # Optional pre-filled form fields (from the RequestForm component)
    organization: str | None = None
    role: str | None = None
    location: str | None = None
    bbox: str | None = None
    observation_date: str | None = None
    forecast_duration: int | None = None
    requested_tasks: list[str] | None = None
    additional_notes: str | None = None
    language: str | None = None
    audience: str | None = None  # general, researcher or officer


class ChatResponse(BaseModel):
    response: str
    session_id: str
    executed_tools: list[str] = []
    artifacts: list[dict[str, Any]] = []
    status: str = "done"
    intent: str | None = None
    missing_fields: list[str] = []
    follow_up_question: str | None = None
    # Multi-agent extensions
    mission_cards: list[dict[str, Any]] = []
    mission_brief: dict[str, Any] | None = None
    active_specialists: list[str] = []
    autonomous_triggers: list[str] = []
    risk_level: str | None = None
    language: str = "en"
    audience: str = "general"
    suggestions: list[dict[str, str]] = []  # next questions, as buttons


# ── Chat endpoint ─────────────────────────────────────────────────────────────

@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Send a message to the AirQ Insight Agent",
    tags=["agent"],
)
async def agent_chat(
    body: ChatRequest,
    current_user: dict = Depends(get_current_user),  # noqa: B008
) -> ChatResponse:
    """
    Converse with the agentic AI assistant.

    - **message**: Natural language query or structured form input
    - **session_id**: Optional session ID for conversation continuity (auto-generated if absent)
    - Form fields (organization, bbox, etc.) pre-populate the agent state
    """
    session_id = body.session_id or str(uuid.uuid4())

    # Build extra state from form fields
    extra: dict[str, Any] = {}
    for field in ("audience", "organization", "role", "location", "bbox", "observation_date",
                  "forecast_duration", "requested_tasks", "additional_notes", "language"):
        val = getattr(body, field, None)
        if val:
            extra[field] = val

    try:
        result = await run_agent(body.message, session_id, extra_state=extra or None)
    except Exception as exc:
        log.exception("Agent execution failed")
        raise HTTPException(status_code=500, detail="The answer could not be made. Please try again.")

    return ChatResponse(
        response=result.get("response") or result.get("follow_up_question", "Something went wrong."),
        session_id=session_id,
        executed_tools=result.get("executed_tools", []),
        artifacts=result.get("artifacts", []),
        status=result.get("status", "done"),
        intent=result.get("intent"),
        missing_fields=result.get("missing_fields", []),
        follow_up_question=result.get("follow_up_question"),
        mission_cards=result.get("mission_cards", []),
        mission_brief=result.get("mission_brief"),
        active_specialists=result.get("active_specialists", []),
        autonomous_triggers=result.get("autonomous_triggers", []),
        risk_level=(result.get("mission_brief") or {}).get("risk_level"),
        language=result.get("language") or "en",
        audience=result.get("audience") or "general",
        suggestions=suggest.after(result),
    )


MAX_FORM_BYTES = 2 * 1024 * 1024


def _form_message(parsed: dict[str, Any]) -> str:
    """The form as a chat message: place, tasks and date only, never its free text or file name."""
    parts = [f"{label}: {value}." for label, value in (("Location", str(parsed.get("location", ""))[:100]),
                                                       ("Tasks", ", ".join(parsed.get("requested_tasks", []))),
                                                       ("Date", str(parsed.get("observation_date", ""))[:20])) if value]
    return " ".join(["Request Form Submission:", *parts, "Please proceed with the analysis."])


# ── DOCX upload endpoint ─────────────────────────────────────────────────────

@router.post(
    "/upload-form",
    response_model=ChatResponse,
    summary="Upload a .docx request form",
    tags=["agent"],
)
async def upload_docx_form(
    file: UploadFile = File(...),  # noqa: B008
    session_id: str | None = Form(None),
    audience: str | None = Form(None),
    current_user: dict = Depends(get_current_user),  # noqa: B008
) -> ChatResponse:
    """
    Upload a structured .docx request form. The agent parses the document,
    extracts all fields, and begins processing the requested tasks.
    """
    if not file.filename or not file.filename.lower().endswith(".docx"):
        raise HTTPException(status_code=422, detail="Only .docx files are accepted")

    file_bytes = await file.read(MAX_FORM_BYTES + 1)
    if len(file_bytes) > MAX_FORM_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 2 MB)")

    from app.agent.docx_parser import parse_docx

    try:
        parsed = await asyncio.to_thread(parse_docx, file_bytes)
    except Exception as exc:
        log.exception("DOCX parsing failed")
        raise HTTPException(status_code=422, detail="This file could not be read as a Word form")

    sid = session_id or str(uuid.uuid4())

    if not parsed:
        return ChatResponse(
            response=(
                "### 📄 Document received\n\n"
                "I have successfully ingested the **NO₂ Air Quality Analysis Request Form** template. "
                "The study area fields and requested analysis checkboxes are currently blank placeholders (`____`).\n\n"
                "**Please provide the target details:**\n"
                "- **City/Region** (e.g. *Mumbai*, *Delhi*, *Pune*)\n"
                "- **Observation Date** (e.g. *2025-11-05*)\n"
                "- **Requested Task** (*downscale*, *forecast*, *report*, or *hotspot*)"
            ),
            session_id=sid,
            status="need_info",
            intent="general_question",
            missing_fields=["location", "observation_date", "requested_tasks"],
            follow_up_question="Which city and observation date should I process for this request form?",
        )

    message = _form_message(parsed)

    try:
        result = await run_agent(message, sid, extra_state={**({"audience": audience} if audience else {}), **parsed})
    except Exception as exc:
        log.exception("Agent execution after DOCX upload failed")
        raise HTTPException(status_code=500, detail="The answer could not be made. Please try again.")

    return ChatResponse(
        response=result.get("response") or result.get("follow_up_question", "Something went wrong."),
        session_id=sid,
        executed_tools=result.get("executed_tools", []),
        artifacts=result.get("artifacts", []),
        status=result.get("status", "done"),
        intent=result.get("intent"),
        missing_fields=result.get("missing_fields", []),
        follow_up_question=result.get("follow_up_question"),
        mission_cards=result.get("mission_cards", []),
        mission_brief=result.get("mission_brief"),
        active_specialists=result.get("active_specialists", []),
        autonomous_triggers=result.get("autonomous_triggers", []),
        risk_level=(result.get("mission_brief") or {}).get("risk_level"),
        language=result.get("language") or "en",
        audience=result.get("audience") or "general",
        suggestions=suggest.after(result),
    )


@router.post(
    "/load-server-form",
    response_model=ChatResponse,
    summary="Load the server-side NO2 Air Quality Analysis Request Form",
    tags=["agent"],
)
async def load_server_form(
    session_id: str | None = None,
    audience: str | None = None,
    current_user: dict = Depends(get_current_user),  # noqa: B008
) -> ChatResponse:
    """Load and parse the official NO2_Air_Quality_Analysis_Request_Form.docx from backend/data."""
    from pathlib import Path

    from app.agent.docx_parser import parse_docx

    doc_path = Path(__file__).resolve().parents[2] / "data" / "sample_inputs" / "NO2_Air_Quality_Analysis_Request_Form.docx"
    if not doc_path.exists():
        raise HTTPException(status_code=404, detail="Server form document not found")

    file_bytes = doc_path.read_bytes()
    try:
        parsed = await asyncio.to_thread(parse_docx, file_bytes)
    except Exception as exc:
        log.exception("Server form parse failed")
        raise HTTPException(status_code=500, detail="The form could not be read")

    sid = session_id or str(uuid.uuid4())

    if not parsed:
        return ChatResponse(
            response=(
                "### 📄 Form Attached: `NO2_Air_Quality_Analysis_Request_Form.docx`\n\n"
                "Loaded the official government **NO₂ Air Quality Analysis Request Form** from `backend/data`.\n\n"
                "The form template is ready. What study parameters would you like to run?\n"
                "- **City/Region** (e.g. *Mumbai*, *Delhi*, *Pune*)\n"
                "- **Observation Date** (e.g. *2025-11-05*)\n"
                "- **Analysis Task** (*downscale map*, *forecast plume*, *hotspot detection*, or *regulatory report*)"
            ),
            session_id=sid,
            status="need_info",
            intent="general_question",
            missing_fields=["location", "observation_date", "requested_tasks"],
            follow_up_question="Which city and date should I analyze using this request form?",
        )

    message = _form_message(parsed)

    try:
        result = await run_agent(message, sid, extra_state={**({"audience": audience} if audience else {}), **parsed})
    except Exception as exc:
        log.exception("Agent execution failed for server form")
        raise HTTPException(status_code=500, detail="The answer could not be made. Please try again.")

    return ChatResponse(
        response=result.get("response") or result.get("follow_up_question", "Something went wrong."),
        session_id=sid,
        executed_tools=result.get("executed_tools", []),
        artifacts=result.get("artifacts", []),
        status=result.get("status", "done"),
        intent=result.get("intent"),
        missing_fields=result.get("missing_fields", []),
        follow_up_question=result.get("follow_up_question"),
        mission_cards=result.get("mission_cards", []),
        mission_brief=result.get("mission_brief"),
        active_specialists=result.get("active_specialists", []),
        autonomous_triggers=result.get("autonomous_triggers", []),
        risk_level=(result.get("mission_brief") or {}).get("risk_level"),
        language=result.get("language") or "en",
        audience=result.get("audience") or "general",
        suggestions=suggest.after(result),
    )
