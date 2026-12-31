from typing import List
from pydantic import BaseModel, Field


class PinpointRequest(BaseModel):
    lat: float
    lon: float
    radius_km: float = 5.0


class PollutionSource(BaseModel):
    name: str
    category: str
    distance_km: float


class PinpointResponse(BaseModel):
    location: dict
    radius_km: float
    sources: List[PollutionSource]
    summary: str


class ListedSite(BaseModel):
    id: str
    name: str = Field(max_length=200)
    lat: float
    lon: float


class ContributionsRequest(BaseModel):
    lat: float
    lon: float
    date: str
    sites: List[ListedSite] = Field(max_length=50)
