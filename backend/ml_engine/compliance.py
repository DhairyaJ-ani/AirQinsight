"""Pollutant-specific compliance engine for AirQ Insight v2.0.

Compares observed or predicted pollutant concentrations against India NAAQS
thresholds and WHO guidelines. Produces versioned compliance records with
exceedance magnitude, status classification and audit metadata.

This module is self-contained: no external network calls, no database access.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Literal

import numpy as np

from .pollutant_config import get_pollutant

log = logging.getLogger(__name__)

# ── WHO interim / guideline targets (µg/m³) ──────────────────────────────
# Source: WHO Air Quality Guidelines 2021
WHO_ANNUAL: dict[str, float] = {
    "pm25": 5.0,   # AQG annual mean
    "pm10": 15.0,  # AQG annual mean
    "no2": 10.0,   # AQG annual mean
    "so2": None,   # WHO uses 24h standard; no annual
    "co": None,    # WHO uses 8h standard
    "o3": None,    # WHO uses peak-season standard
}
WHO_24H: dict[str, float | None] = {
    "pm25": 15.0,
    "pm10": 45.0,
    "no2": 25.0,
    "so2": 40.0,
    "co": None,    # 8h: 4 mg/m³ — skip for now
    "o3": None,
}

ComplianceStatus = Literal["compliant", "approaching", "exceeded", "insufficient_data"]

APPROACHING_FRACTION = 0.80  # >80% of threshold = "approaching"


@dataclass
class ComplianceRecord:
    """One compliance assessment for a pollutant at a location / period."""
    pollutant: str
    averaging_period: str          # "annual", "24h"
    concentration_ugm3: float | None
    unit: str

    # India NAAQS
    naaqs_threshold: float | None
    naaqs_status: ComplianceStatus
    naaqs_exceedance_fraction: float | None  # concentration / threshold - 1

    # WHO guideline (informational)
    who_threshold: float | None
    who_status: ComplianceStatus

    # Metadata
    source: str = "observation"          # "observation" | "model" | "forecast"
    location_name: str | None = None
    lat: float | None = None
    lon: float | None = None
    timestamp: str | None = None
    model_version: str | None = None
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _classify(
    value: float | None,
    threshold: float | None,
    approaching_fraction: float = APPROACHING_FRACTION,
) -> tuple[ComplianceStatus, float | None]:
    """Return (status, exceedance_fraction)."""
    if value is None or np.isnan(value) or threshold is None:
        return "insufficient_data", None
    frac = value / threshold - 1.0
    if value > threshold:
        return "exceeded", round(frac, 3)
    if value >= threshold * approaching_fraction:
        return "approaching", round(frac, 3)
    return "compliant", round(frac, 3)


def assess_point(
    pollutant: str,
    concentration: float | None,
    averaging_period: str = "annual",
    source: str = "observation",
    location_name: str | None = None,
    lat: float | None = None,
    lon: float | None = None,
    timestamp: str | None = None,
    model_version: str | None = None,
) -> ComplianceRecord:
    """Assess compliance for a single concentration value.

    Parameters
    ----------
    pollutant : str
        One of the keys in ``POLLUTANTS`` (e.g. "pm25", "no2").
    concentration : float | None
        Measured or modelled concentration in the pollutant's native unit.
        Pass ``None`` if data is unavailable.
    averaging_period : str
        ``"annual"`` or ``"24h"``.
    """
    cfg = get_pollutant(pollutant)

    if averaging_period == "annual":
        naaqs_thr = cfg.naaqs_annual
        who_thr = WHO_ANNUAL.get(pollutant)
    elif averaging_period == "24h":
        naaqs_thr = cfg.naaqs_24h
        who_thr = WHO_24H.get(pollutant)
    else:
        raise ValueError(f"averaging_period must be 'annual' or '24h', got {averaging_period!r}")

    # Validate plausibility
    if concentration is not None and (
        concentration < cfg.min_valid or concentration > cfg.max_valid
    ):
        log.warning(
            "Concentration %.1f %s is outside valid range [%.1f, %.1f] for %s",
            concentration, cfg.unit, cfg.min_valid, cfg.max_valid, pollutant,
        )
        concentration = None

    naaqs_status, naaqs_exc = _classify(concentration, naaqs_thr)
    who_status, _ = _classify(concentration, who_thr)

    return ComplianceRecord(
        pollutant=pollutant,
        averaging_period=averaging_period,
        concentration_ugm3=round(float(concentration), 3) if concentration is not None else None,
        unit=cfg.unit,
        naaqs_threshold=naaqs_thr,
        naaqs_status=naaqs_status,
        naaqs_exceedance_fraction=naaqs_exc,
        who_threshold=who_thr,
        who_status=who_status,
        source=source,
        location_name=location_name,
        lat=lat,
        lon=lon,
        timestamp=timestamp or datetime.utcnow().isoformat(),
        model_version=model_version,
    )

