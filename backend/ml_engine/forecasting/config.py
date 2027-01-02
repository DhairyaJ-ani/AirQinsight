"""Configuration for the spatiotemporal NO₂ forecasting engine.

All physical constants, architecture hyper-parameters and output settings
are collected here so that a single ForecastConfig object fully specifies
an experiment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------

@dataclass
class PhysicsConfig:
    """Parameters for the improved advection-diffusion-reaction solver."""

    # Internal timestep (seconds). Default 300s (5 min).
    dt_s: float = 300.0

    # Output interval. The solver accumulates steps and exports at every 30-min mark.
    export_interval_min: int = 30

    # Maximum forecast horizon in minutes.
    max_horizon_min: int = 120

    # Horizontal eddy diffusivity (m²/s). Default 50.0.
    diffusivity_m2_s: float = 50.0

    # Daytime NO₂ chemical lifetime via OH oxidation (hours). Default 4.0h.
    lifetime_h: float = 4.0

    # Emission mode: "persistent" = sources keep emitting, "none" = free plume.
    emission_mode: str = "persistent"

    # How often ERA5 winds are refreshed.
    wind_update_interval_min: int = 60

    # Mass-conservation tolerance: back-projection is skipped if the relative
    # mass error is already below this threshold.
    mass_tol: float = 1e-4

    # Dynamic hourly wind continuous temporal interpolation
    enable_dynamic_wind: bool = True

    # Lightweight terrain-aware flow deflection & stagnation using DEM and slope
    enable_terrain_effect: bool = True

    # Source persistence with categorization (power plants, industrial, traffic)
    enable_source_persistence: bool = True

    # --- Pollutant-specific physics (defaults reproduce the NO₂ reference) ---
    # Registry key from pollutant_config.POLLUTANTS; names the output variable.
    pollutant: str = "no2"

    # Concentration unit written to output attrs.
    units: str = "ug m-3"

    # Dry-deposition velocity (m/s). None/0 = no deposition sink.
    deposition_velocity_ms: float | None = None

    # Mixing-layer depth (m) used to turn deposition velocity into a loss
    # rate v_d / H. A per-call ERA5 boundary-layer height overrides this.
    mixing_height_m: float = 500.0

    # Interpolation order for advecting the concentration field: 1 = bilinear
    # (original NO₂ behaviour, adds ~15-25 m²/s of numerical diffusion along the
    # wind at 250 m cells), 3 = cubic (matches the analytic Gaussian-puff spread).
    advection_order: int = 1

    # "rescale": after each export frame, rescale the field so its total equals
    #            the initial total (original NO₂ behaviour).
    # "none":    leave the budget alone, so decay, deposition and outflow show
    #            up in mass_error instead of being hidden by rescaling.
    mass_policy: str = "rescale"

    @classmethod
    def for_pollutant(cls, key: str, **overrides) -> "PhysicsConfig":
        """Build a config from the pollutant registry.

        NO₂ keeps the original behaviour. Every other pollutant takes its
        diffusivity, chemical lifetime and deposition velocity from
        ``pollutant_config`` and stops rescaling the mass budget, because
        rescaling would cancel the loss terms, and use cubic advection. A
        lifetime of ``None`` means chemically conservative on forecast timescales.
        """
        from ..pollutant_config import get_pollutant

        p = get_pollutant(key)
        kwargs = dict(
            pollutant=p.key,
            units={"µg/m³": "ug m-3", "mg/m³": "mg m-3"}.get(p.unit, p.unit),
            diffusivity_m2_s=p.diffusivity_m2_s,
            lifetime_h=p.chemical_lifetime_h if p.chemical_lifetime_h else float("inf"),
            deposition_velocity_ms=p.deposition_velocity_ms,
            mass_policy="rescale" if p.key == "no2" else "none",
            advection_order=1 if p.key == "no2" else 3,
        )
        kwargs.update(overrides)
        return cls(**kwargs)

    @property
    def horizon_steps(self) -> list[int]:
        """Export times in minutes: [30, 60, 90, 120, ...]."""
        return list(range(
            self.export_interval_min,
            self.max_horizon_min + 1,
            self.export_interval_min,
        ))

    @classmethod
    def from_env(cls) -> "PhysicsConfig":
        """Build PhysicsConfig reading environment overrides if present."""
        import os
        dt = float(os.getenv("INTERNAL_TIMESTEP", "300"))
        interval = int(os.getenv("FORECAST_INTERVAL", "30"))
        max_h = int(os.getenv("MAX_FORECAST_HORIZON", "120"))
        diff = float(os.getenv("DIFFUSION_COEFFICIENT", "50.0"))
        life = float(os.getenv("PHOTOCHEMICAL_LIFETIME_HOURS", "4.0"))
        dyn_wind = os.getenv("ENABLE_DYNAMIC_WIND", "true").lower() in ("true", "1", "yes")
        terrain = os.getenv("ENABLE_TERRAIN_EFFECT", "true").lower() in ("true", "1", "yes")
        persist = os.getenv("ENABLE_SOURCE_PERSISTENCE", "true").lower() in ("true", "1", "yes")
        return cls(
            dt_s=dt,
            export_interval_min=interval,
            max_horizon_min=max_h,
            diffusivity_m2_s=diff,
            lifetime_h=life,
            enable_dynamic_wind=dyn_wind,
            enable_terrain_effect=terrain,
            enable_source_persistence=persist,
        )


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

@dataclass
class OutputConfig:
    """File export settings."""

    # Root directory for forecast outputs.
    output_dir: Path = Path("outputs/forecasts")

    # Coordinate reference system.
    crs: str = "EPSG:4326"

    # Whether to write GeoTIFF files.
    write_geotiff: bool = True

    # Whether to write NetCDF files.
    write_netcdf: bool = True

    # Whether to write GeoJSON wind vectors.
    write_wind_geojson: bool = True

    # Whether to write confidence maps.
    write_confidence: bool = True

    # Filename stem pattern.  {horizon:04d} → forecast_0030, forecast_0060, …
    filename_pattern: str = "forecast_{horizon:04d}"

    # GeoJSON wind vector grid stride (skip every N pixels to thin arrows).
    wind_arrow_stride: int = 20


# ---------------------------------------------------------------------------
# Master config
# ---------------------------------------------------------------------------

@dataclass
class ForecastConfig:
    """Master configuration object for the spatiotemporal forecasting engine."""

    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    # Earth Engine project (overridden by EE_PROJECT env var at runtime).
    ee_project: str | None = None

    # If True, log detailed step-by-step timing.
    verbose: bool = False

    @classmethod
    def for_pollutant(cls, key: str, **physics_overrides) -> "ForecastConfig":
        """Forecast config whose physics solver uses ``key``'s own parameters."""
        return cls(physics=PhysicsConfig.for_pollutant(key, **physics_overrides))
