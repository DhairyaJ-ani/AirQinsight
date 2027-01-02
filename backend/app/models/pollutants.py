from pydantic import BaseModel
from typing import Optional


class PollutantInfo(BaseModel):
    key: str
    display_name: str
    formula: str
    unit: str
    naaqs_annual: Optional[float]
    naaqs_24h: Optional[float]
    has_sentinel5p: bool
    description: str

