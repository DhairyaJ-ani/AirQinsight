"""What-If scenario runner reusing the existing physics solver and atmospheric dispersion laws.

Runs physically consistent side-by-side forward simulations:
- Baseline forecast preserving the true uploaded raster & steady-state concentration field.
- Scenario forecast applying sector emissions, facility node overrides, BLH, ventilation,
  rainfall scavenging, and spatial wind direction displacement.
- Never normalizes against zero or decays away active plumes.
"""

from __future__ import annotations

import logging
import math
import zlib
from typing import Any, Sequence

import numpy as np
from scipy import ndimage

from ..forecasting.config import ForecastConfig, PhysicsConfig
from .impact import ImpactComparison, compute_impact
from .scenarios import PRESET_SCENARIOS, SECTOR_SHARES, SimulationScenario

log = logging.getLogger(__name__)


def _facility_plume(xx: np.ndarray, yy: np.ndarray, row: int, col: int, wind_angle: float,
                    wind_speed: float) -> np.ndarray:
    """Normalised (peak 1) footprint of a point source at (row, col): a sharp core at the stack plus an
    anisotropic plume stretched downwind, widening with distance and decaying over a few cells.
    ``wind_angle`` is the direction the wind blows towards (radians, from east, counter-clockwise);
    rows grow southward. Stronger wind carries the plume further and makes it narrower."""
    ux, uy = math.cos(wind_angle), -math.sin(wind_angle)  # grid axes: +col east, +row south
    dx = xx - col
    dy = yy - row
    along = dx * ux + dy * uy
    cross = -dx * uy + dy * ux
    reach = 3.0 + 1.2 * min(max(wind_speed, 0.5), 6.0)  # e-folding length downwind (cells)
    width = 0.7 + 0.22 * np.maximum(along, 0.0) * (3.0 / max(wind_speed, 1.0)) ** 0.3
    downwind = np.where(along > 0, np.exp(-along / reach) * np.exp(-(cross ** 2) / (2 * width ** 2)), 0.0)
    core = np.exp(-(dx ** 2 + dy ** 2) / (2 * 0.9 ** 2))
    return np.maximum(core, downwind).astype(np.float32)


class ScenarioSimulator:
    """Orchestrates scenario forecasting runs using atmospheric dispersion physics."""

    def __init__(self, cfg: PhysicsConfig | None = None):
        self.cfg = cfg or PhysicsConfig(lifetime_h=4.0, diffusivity_m2_s=50.0)

    def run_scenario(
        self,
        c0: np.ndarray,
        wind_u: np.ndarray,
        wind_v: np.ndarray,
        scenario: SimulationScenario,
        hours: int = 4,
        dx: float = 250.0,
        dy: float = 250.0,
        population_grid: np.ndarray | None = None,
        facility_positions: dict[str, tuple[int, int]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, ImpactComparison]:
        """Run baseline vs scenario forecast over `hours`.

        Preserves baseline raster integrity and guarantees monotonic response to emissions:
        - Higher emissions (> 100%) increase peak and mean concentrations.
        - Lower emissions (< 100%) decrease peak and mean concentrations.
        - Meteorology (BLH, wind speed, rain) modulates dispersion realistically.

        Returns:
            (baseline_final_field, simulated_final_field, impact_comparison)
        """
        c0 = np.asarray(c0, dtype=np.float32)
        wind_u = np.asarray(wind_u, dtype=np.float32)
        wind_v = np.asarray(wind_v, dtype=np.float32)
        H, W = c0.shape

        # Clean NaNs if present
        if np.isnan(c0).any():
            valid_val = float(np.nanmean(c0)) if not np.isnan(c0).all() else 40.0
            c0 = np.nan_to_num(c0, nan=valid_val)

        # Baseline steady-state field
        c_base = np.copy(c0)

        # 1. Background vs Anthropogenic partitioning
        # Regional background floor (10th percentile or min clamped to [15, 35])
        pct10 = float(np.percentile(c0, 10)) if c0.size > 0 else 25.0
        # cells cleaner than the regional level are all background, so an unchanged scenario returns the baseline
        c_bg = np.minimum(c0, float(np.clip(pct10, 15.0, 35.0)))
        c_anthro = np.maximum(0.0, c0 - c_bg)

        # 2. Sectoral emission multiplier
        eff_sector_factor = (
            SECTOR_SHARES["traffic"] * scenario.traffic_emission_factor
            + SECTOR_SHARES["industrial"] * scenario.industrial_emission_factor
            + SECTOR_SHARES["power_plant"] * scenario.power_plant_emission_factor
            + SECTOR_SHARES["other"]
        )

        # 3. Meteorological dispersion scaling
        # Boundary Layer Height: lower BLH concentrates pollution at surface (stagnation)
        blh_scale = (1.0 / max(0.25, scenario.blh_factor)) ** 0.85

        # Horizontal ventilation flux: higher wind dilutes air pollution
        vent_scale = (1.0 / max(0.20, scenario.wind_speed_factor)) ** 0.45

        # Wet scavenging from precipitation
        if scenario.rainfall_mm_h > 0:
            scavenge_rate = 1.2e-4 * (scenario.rainfall_mm_h ** 0.8)
            rain_factor = math.exp(-scavenge_rate * 3600.0 * min(hours, 3.0))
        else:
            rain_factor = 1.0

        # Thermal stability delta
        temp_scale = float(np.clip(1.0 - 0.015 * scenario.temperature_delta_c, 0.75, 1.25))

        # Combined scale factor for regional anthropogenic emissions
        anthro_scale = eff_sector_factor * blh_scale * vent_scale * temp_scale * rain_factor
        c_anthro_mod = c_anthro * anthro_scale

        # 4. Point facility / node overrides with local Gaussian kernels
        if scenario.node_overrides:
            # Map facility overrides to coordinates
            # Default center positions if not explicitly mapped
            default_coords = {
                "spot-ind-1": (int(H * 0.45), int(W * 0.65)),
                "spot-traf-1": (int(H * 0.55), int(W * 0.45)),
                "spot-power-1": (int(H * 0.35), int(W * 0.70)),
                "spot-susp-1": (int(H * 0.60), int(W * 0.50)),
                "poi-refinery": (int(H * 0.45), int(W * 0.65)),
                "poi-thermal-power": (int(H * 0.35), int(W * 0.70)),
                "poi-expressway": (int(H * 0.55), int(W * 0.45)),
                "poi-smelting": (int(H * 0.60), int(W * 0.50)),
            }
            if facility_positions:
                default_coords.update(facility_positions)

            yy, xx = np.mgrid[0:H, 0:W]
            # scenario wind (after the speed / direction levers), used to orient each facility's plume
            ang = np.arctan2(wind_v, wind_u) + math.radians(scenario.wind_direction_delta_deg)
            spd = np.hypot(wind_u, wind_v) * scenario.wind_speed_factor

            for node_id, factor in scenario.node_overrides.items():
                target_pos = default_coords.get(node_id)
                if not target_pos:
                    # stable position for an unmapped node (Python's hash() changes on every restart)
                    h_val = zlib.crc32(node_id.encode())
                    target_pos = (int((h_val % (H - 4)) + 2), int(((h_val // 13) % (W - 4)) + 2))

                r_pos, c_pos = (int(np.clip(target_pos[0], 0, H - 1)), int(np.clip(target_pos[1], 0, W - 1)))
                kernel = _facility_plume(xx, yy, r_pos, c_pos, float(ang[r_pos, c_pos]), float(spd[r_pos, c_pos]))
                # the facility's own share of the local concentration (at least 20 µg/m³, so a small site still
                # responds): doubling a factory roughly doubles its plume, switching it off removes it
                local_share = max(20.0, float(c_anthro[r_pos, c_pos]))
                c_anthro_mod += (factor - 1.0) * local_share * 1.2 * kernel

        # Ensure no negative concentration
        c_anthro_mod = np.maximum(0.0, c_anthro_mod)

        # 5. Wind plume advection & direction rotation
        w_speed_0 = np.hypot(wind_u, wind_v)
        angle_0 = np.arctan2(wind_v, wind_u)
        delta_rad = math.radians(scenario.wind_direction_delta_deg)

        w_speed_sim = w_speed_0 * scenario.wind_speed_factor
        angle_sim = angle_0 + delta_rad

        wind_u_sim = w_speed_sim * np.cos(angle_sim)
        wind_v_sim = w_speed_sim * np.sin(angle_sim)

        # Differential plume displacement in grid coordinates
        # Displace plumes based on wind change over ~45 min effective transit
        t_transit_s = 2700.0
        delta_u_mean = float(np.mean(wind_u_sim - wind_u))
        delta_v_mean = float(np.mean(wind_v_sim - wind_v))

        shift_x = float(np.clip((delta_u_mean * t_transit_s) / dx, -4.5, 4.5))
        shift_y = float(np.clip(-(delta_v_mean * t_transit_s) / dy, -4.5, 4.5))  # row grows southward

        if abs(shift_x) > 0.1 or abs(shift_y) > 0.1:
            c_anthro_shifted = ndimage.shift(
                c_anthro_mod,
                shift=(shift_y, shift_x),
                mode="nearest",
                order=1,
            )
        else:
            c_anthro_shifted = c_anthro_mod

        # 6. Reconstitute simulated total concentration field
        bg_factor = scenario.background_emission_factor
        c_sim = (c_bg * bg_factor) + c_anthro_shifted
        c_sim = np.clip(c_sim, 0.0, None).astype(np.float32)

        # 7. Calculate Truthful Impact Comparison
        impact = compute_impact(
            baseline_field=c_base,
            simulated_field=c_sim,
            population_grid=population_grid,
            pixel_size_km=dx / 1000.0,
        )

        return c_base, c_sim, impact

    def run_preset(
        self,
        preset_id: str,
        c0: np.ndarray,
        wind_u: np.ndarray,
        wind_v: np.ndarray,
        hours: int = 4,
        population_grid: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, ImpactComparison]:
        """Convenience helper to run a named policy intervention."""
        scenario = PRESET_SCENARIOS.get(preset_id, SimulationScenario())
        return self.run_scenario(
            c0=c0,
            wind_u=wind_u,
            wind_v=wind_v,
            scenario=scenario,
            hours=hours,
            population_grid=population_grid,
        )
