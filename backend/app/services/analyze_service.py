import asyncio
import math

from fastapi import HTTPException
from supabase import Client

from app.models.analyze import PinpointResponse, PollutionSource
from app.services import pois_service
from app.services.activity_service import log_activity


def _distance_km(lat: float, lon: float, lat2: float, lon2: float) -> float:
    return math.hypot((lat2 - lat) * 111.2, (lon2 - lon) * 111.2 * math.cos(math.radians(lat)))


async def pinpoint_sources(
    supabase: Client,
    user_id: str,
    lat: float,
    lon: float,
    radius_km: float,
) -> PinpointResponse:
    """The nearest mapped sites (OpenStreetMap) around a point. No shares: nobody has measured them."""
    dlat = radius_km / 111.2
    dlon = dlat / math.cos(math.radians(lat))
    try:
        area = await asyncio.to_thread(pois_service.get_pois, (lon - dlon, lat - dlat, lon + dlon, lat + dlat))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    found = sorted(((_distance_km(lat, lon, *p["coordinates"]), p) for p in area["points"]), key=lambda f: f[0])
    sources = [
        PollutionSource(name=p["name"], category=p["category"], distance_km=round(d, 1))
        for d, p in found
        if d <= radius_km
    ][:3]

    await log_activity(
        supabase,
        user_id,
        "ANALYZE_PINPOINT",
        {"lat": lat, "lon": lon, "radius_km": radius_km},
    )

    return PinpointResponse(
        location={"lat": lat, "lon": lon},
        radius_km=radius_km,
        sources=sources,
        summary=(
            f"Nearest mapped site: {sources[0].name}, {sources[0].distance_km} km away. "
            "Being close does not prove that it causes the NO\u2082 here."
            if sources
            else f"No mapped pollution site within {radius_km:g} km."
        ),
    )
