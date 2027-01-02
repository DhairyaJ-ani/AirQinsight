"""The list of supported pollutants."""

from fastapi import APIRouter

from app.models.pollutants import PollutantInfo
from ml_engine.pollutant_config import list_pollutants

router = APIRouter(tags=["pollutants"])


@router.get(
    "/",
    response_model=list[PollutantInfo],
    summary="List supported pollutants",
    description=(
        "Returns all pollutants supported by the multi-pollutant pipeline: "
        "NO₂, PM₂.₅, PM₁₀, SO₂, CO, O₃. Includes NAAQS thresholds and data availability."
    ),
)
async def list_supported_pollutants() -> list[PollutantInfo]:
    return [PollutantInfo(**p) for p in list_pollutants()]
