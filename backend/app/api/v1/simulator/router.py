"""What-If Simulator API router — runs scenario forecasts, compliance & reports."""

from __future__ import annotations

import asyncio
import re
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.dependencies import get_current_user
from app.models.simulator import SimulatorReportRequest, SimulatorRunRequest
from app.services.simulator_service import simulate
from ml_engine.report.pdf import build_simulation_report_pdf
from ml_engine.simulator import PRESET_SCENARIOS

router = APIRouter()


@router.get(
    "/presets",
    summary="Get available policy simulation presets",
    tags=["simulator"],
)
async def get_presets(
    current_user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Return curated policy intervention scenarios."""
    return {
        "presets": [
            {
                "id": k,
                "name": v.name,
                "description": v.description,
                "wind_speed_factor": v.wind_speed_factor,
                "wind_direction_delta_deg": v.wind_direction_delta_deg,
                "temperature_delta_c": v.temperature_delta_c,
                "humidity_pct": v.humidity_pct,
                "rainfall_mm_h": v.rainfall_mm_h,
                "blh_factor": v.blh_factor,
                "traffic_emission_factor": v.traffic_emission_factor,
                "industrial_emission_factor": v.industrial_emission_factor,
                "power_plant_emission_factor": v.power_plant_emission_factor,
                "construction_emission_factor": v.construction_emission_factor,
                "background_emission_factor": v.background_emission_factor,
            }
            for k, v in PRESET_SCENARIOS.items()
        ]
    }


@router.post(
    "/run",
    summary="Run live physics-based what-if scenario simulation",
    tags=["simulator"],
)
async def run_simulation(
    body: SimulatorRunRequest,
    current_user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Execute scenario simulation using atmospheric dispersion laws and the day's ground-level NO₂ map.

    Returns ``status: "no_data"`` with a ``message`` when no map is stored for the area and day,
    and ``estimated: true`` when clouds hid the whole area and the map is the model's gap-filled estimate.

    Computes:
    - Truthful baseline & simulated 2D concentration fields
    - Quantitative impact (peak NO2 delta, exposed population change, plume shift)
    - Truthful compliance flags (CPCB & WHO)
    - SHAP drivers of the day's map at its main hotspots (they explain the map, not the scenario)
    """
    return await asyncio.to_thread(simulate, body)


@router.post(
    "/report",
    summary="Download dedicated Simulation Impact Report PDF",
    tags=["simulator"],
    response_class=StreamingResponse,
)
async def download_simulation_report(
    body: SimulatorReportRequest,
    current_user: dict = Depends(get_current_user),
) -> StreamingResponse:
    """Generate and stream a high-resolution, Unicode-formatted Simulation Impact Report PDF."""
    pdf_bytes = build_simulation_report_pdf(body.model_dump())
    import io

    stream = io.BytesIO(pdf_bytes)
    stream.seek(0)
    area = re.sub(r"[^A-Za-z0-9]+", "_", body.region_name).strip("_")[:40] or "area"
    filename = f"Simulation_Impact_Report_{area}.pdf"
    return StreamingResponse(
        stream,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Report-Type": "SimulationImpact",
        },
    )
