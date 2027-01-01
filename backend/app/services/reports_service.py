import logging
import asyncio
import io
import re
from typing import List, Optional

from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from supabase import Client

from app.core.config import settings
from app.services.activity_service import log_activity
from app.services import upload_data
from ml_engine.cities import city_bbox
from ml_engine.report import analyse_area as build_analysis
from ml_engine.report import analyse_upload, generate_upload_report
from ml_engine.report.chat import answer_question
from ml_engine.report import generate_report as build_report


def _parse_bbox(bbox: str) -> List[float]:
    try:
        values = [float(v.strip()) for v in bbox.split(",")]
    except ValueError:
        raise HTTPException(status_code=422, detail="bbox must be four comma-separated numbers")
    if len(values) != 4 or not (values[0] < values[2] and values[1] < values[3]):
        raise HTTPException(status_code=422, detail="bbox must be min_lon,min_lat,max_lon,max_lat")
    return values


def _upload_area(data_source: Optional[str], bbox: str, city: Optional[str]) -> Optional[tuple]:
    """The area to report on from the uploaded days; None when they do not cover it (use satellite maps then)."""
    if data_source != "upload":
        return None
    area = tuple(_parse_bbox(bbox))
    try:
        area = city_bbox(city) if city else area
    except KeyError:  # not a known city: the bounding box
        pass
    return area if upload_data.covers(area) else None


def _filename(region_name: str, date: str, language: str, audience: str = "general") -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", region_name).strip("_")[:40] or "area"
    kind = {"researcher": "paper", "officer": "file_note"}.get(audience, "report")
    return f"no2_{kind}_{slug}_{date}_{language}.pdf"


async def _call_engine(fn, bbox: str, city: Optional[str], **kwargs):
    """Run an ML engine report function off the event loop for a known city (falling back to the bbox for
    an unknown name) and map engine errors to HTTP errors."""
    parsed_bbox = tuple(_parse_bbox(bbox))
    kwargs["ee_project"] = settings.EE_PROJECT
    try:
        try:
            return await asyncio.to_thread(fn, **({"city": city} if city else {"bbox": parsed_bbox}), **kwargs)
        except KeyError:  # unknown city name: fall back to the bounding box
            return await asyncio.to_thread(fn, bbox=parsed_bbox, **kwargs)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:  # Earth Engine outage / quota, missing satellite data
        logging.getLogger(__name__).exception("Request failed")
        raise HTTPException(status_code=503, detail="Report generation failed. Please try again later.") from exc


async def analyse_area(
    region_name: str,
    bbox: str,
    end_date: str,
    language: str = "en",
    city: Optional[str] = None,
    data_source: Optional[str] = None,
) -> dict:
    """
    The report's analysis as JSON for the web page: the area's NO2 on ``end_date`` against the CPCB NAAQS
    and WHO standards, hotspots, population exposure, forecast alerts and the weather-adjusted trend.
    Uses the same cached pipeline run as the PDF and never calls Gemini.
    """
    area = _upload_area(data_source, bbox, city)
    if area:
        try:
            return await asyncio.to_thread(analyse_upload, upload_data.period_dir(end_date[:10]), end_date[:10], region_name, language,
                                           settings.EE_PROJECT, area)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except Exception as exc:  # no model output for the uploaded data yet
            logging.getLogger(__name__).exception("Request failed")
            raise HTTPException(status_code=503, detail="Report generation failed. Please try again later.") from exc
    return await _call_engine(build_analysis, bbox, city, date=end_date[:10], area_name=region_name,
                              language=language)


def _drone_mission(region_name: str, bbox: str, date: str, language: str) -> Optional[dict]:
    """The places and flight plans the drone report is about, worded in ``language``; None without a stored map of the day."""
    from app.agent.translations import translate
    from app.services import case_service, flight_service
    from app.services.map_picture import map_png

    try:
        mission = flight_service.day_mission(date, tuple(_parse_bbox(bbox)), region_name)  # the chat's own area, so both name the same places
    except LookupError:
        return None
    return {**mission, "kind": "drone", "date": date, "picture": map_png(date, None, None) if mission["targets"] else None,
            "lines": [*(translate(line, language) for line in mission["lines"]), *case_service.place_facts(mission["targets"], date, language)]}


def sources_brief(bbox: str, date: str, language: str) -> list[str]:
    """What adds NO2, as markdown lines in ``language``: the published city shares, then the day's 250 m hotspots with what moves each."""
    from app.agent import indic
    from app.agent.understanding import ANSWERS

    shares = indic.ANSWERS.get(language, ANSWERS)["faq:shares"].split("\n\n")[:-1]  # the last paragraph points to the map
    return [*(line for part in shares for line in part.split("\n")), *hotspot_lines(bbox, date, language)]


def hotspot_lines(bbox: str, date: str, language: str) -> list[str]:
    """The day's highest 250 m cells with what moves each; empty without a stored map."""
    from app.services import site_evidence
    from app.services.simulator_service import _find_run
    from ml_engine.report.texts import SOURCES_HOTSPOTS
    from ml_engine.xai.surface_shap import explain_hotspots

    try:
        explained = explain_hotspots(*_find_run(date, tuple(_parse_bbox(bbox))), area=tuple(_parse_bbox(bbox)))
    except LookupError:
        return []
    lines = [SOURCES_HOTSPOTS[language].format(base=explained["base_value"])]
    for h in explained["hotspots"]:
        moved = ", ".join(f"{r['label']} {r['ugm3']:+.1f}" for r in site_evidence.driver_rows(h["drivers"], language))
        lines.append(f"- {h['near']} ({h['lat']:.3f}°N, {h['lon']:.3f}°E): **{h['value']:.0f} µg/m³**. {moved}")
    return lines


def _sources_focus(bbox: str, date: str, language: str) -> dict:
    """``sources_brief`` as plain text for the PDF."""
    plain = [re.sub(r"\[(.+?)\]\((\S+?)\)", r"\1 (\2)", line).replace("**", "").replace("ₓ", "x")  # not in the PDF font
             for line in sources_brief(bbox, date, language)]
    return {"kind": "sources", "date": date, "plans": [], "lines": [re.sub(r"^- ", "• ", line) for line in plain]}


def _case_focus(region_name: str, date: str, language: str) -> Optional[dict]:
    """The case file of a neighbourhood for the PDF, with the day's map; None without a stored map of the day."""
    from app.services.case_service import brief
    from app.services.map_picture import map_png
    from app.agent.places import PLACES

    try:
        case = brief(region_name, date, language)
    except LookupError:
        return None
    return {"kind": "case", "date": date, "plans": case["plans"], "lines": case["lines"], "picture": map_png(date, *PLACES[region_name][:2])}


async def generate_report(
    supabase: Client,
    user_id: str,
    region_name: str,
    bbox: str,
    start_date: str,
    end_date: str,
    language: str = "en",
    use_ai: bool = True,
    city: Optional[str] = None,
    data_source: Optional[str] = None,
    focus: Optional[str] = None,
    audience: str = "general",
) -> StreamingResponse:
    """
    Generate the area NO2 report as a PDF.

    The ML engine maps the area for the 30 days up to ``end_date`` (cached after the first request),
    compares the report day with the CPCB NAAQS / WHO standards and adds hotspots, population
    exposure, forecast alerts and the weather-adjusted trend. The narrative sections come from Gemini
    when a key is configured (one call per report, cached) and from built-in templates otherwise.

    Args:
        supabase: Active Supabase client.
        user_id: UUID of the requesting user.
        region_name: Display name for the area (shown in the report).
        bbox: "min_lon,min_lat,max_lon,max_lat".
        start_date: Start of the requested period (informational; trends use 30 days up to end_date).
        end_date: The day the report describes.
        language: "en", "hi" or "mr".
        use_ai: Whether to try the Gemini narrative.
        city: Optional known city name; overrides bbox.
        focus: "drone" for a report on where a drone was needed that day, "sources" for one on what adds NO2, "case" for a neighbourhood's case file (the general report when the day has no stored map).
        audience: "researcher" for a paper in English, "officer" for a note for the file with the law.
    """
    if audience == "researcher":
        language = "en"  # papers are in English, the evidence lines too
    brief = await asyncio.to_thread(_drone_mission, region_name, bbox, end_date[:10], language) if focus == "drone" else None
    if focus == "sources":
        brief = await asyncio.to_thread(_sources_focus, bbox, end_date[:10], language)
    elif focus == "case":
        brief = await asyncio.to_thread(_case_focus, region_name, end_date[:10], language)
        if brief is None:
            raise HTTPException(status_code=422, detail="A case file needs a known Mumbai neighbourhood and a day with a stored map")
    area = _upload_area(data_source, bbox, city)
    if area:
        try:
            pdf_bytes, meta = await asyncio.to_thread(
                generate_upload_report, upload_data.period_dir(end_date[:10]), end_date[:10], region_name, language, use_ai,
                settings.EE_PROJECT, settings.GEMINI_API_KEY, area, brief, audience)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except Exception as exc:  # e.g. no uploaded files
            logging.getLogger(__name__).exception("Request failed")
            raise HTTPException(status_code=503, detail="Report generation failed. Please try again later.") from exc
    else:
        pdf_bytes, meta = await _call_engine(
            build_report, bbox, city, date=end_date[:10], area_name=region_name, language=language, use_ai=use_ai,
            gemini_api_key=settings.GEMINI_API_KEY, drone=brief, audience=audience,
        )

    await log_activity(
        supabase,
        user_id,
        "EXPORT_REPORT",
        {"region_name": region_name, "bbox": bbox, "start_date": start_date, "end_date": end_date,
         "language": meta["language"], "narrative": meta["narrative"]},
    )

    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{_filename(region_name, meta["date"], meta["language"], audience)}"',
            "X-Report-Status": meta["status"],
            "X-Report-Narrative": meta["narrative"],
            "X-Report-Language": meta["language"],
            "X-Report-Notice": meta.get("notice") or "",
        },
    )


async def chat_answer(question: str, context: dict, language: str = "en", history: Optional[list] = None) -> dict:
    """Gemini's answer to a typed question from the AI model's output for the area (``answer`` is None when
    AI is unavailable; the page then answers from its templates; ``source`` is ai / guardrail / none)."""
    answer, source = await asyncio.to_thread(answer_question, question, context, language, history or [],
                                             settings.GEMINI_API_KEY)
    return {"answer": answer, "source": source}
