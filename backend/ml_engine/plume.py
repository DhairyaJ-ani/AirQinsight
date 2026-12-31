"""Half-hourly plume between daily satellite maps, moved by the real hourly wind.

The satellite passes once a day. Between two passes the field is carried by ERA5 wind, spreads, decays and is
refilled by its sources (the project's advection-diffusion solver):

* The sources are whatever keeps the observed map steady under the wind of the pass itself. The observed pattern
  already contains that wind's drift, so the plume bends only when the wind changes. Moving the whole map downwind
  instead was measured to be worse than not moving it (docs/physics_hindcast_report.md, protocol B).
* The run misses the next satellite map by some amount. That difference is added gradually, so the animation equals
  the satellite at every pass and never jumps.

The frames between two passes are a physical estimate, not observations.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .forecasting.config import PhysicsConfig
from .forecasting.physics import ImprovedPhysicsSolver

STEP_MIN = 30
MEMORY_H = 4.0  # the wind replaces the air of a 40 km area within a few hours, however long a pollutant itself lives


def wind_at(met: pd.DataFrame, when: pd.Timestamp) -> tuple[float, float]:
    """(east, north) wind in m/s at ``when`` (UTC), interpolated between the hours of ``met``."""
    t = met["time_utc"].to_numpy("datetime64[ns]").astype(np.int64)
    at = np.int64(pd.Timestamp(when).as_unit("ns").value)
    if not t[0] - 3.6e12 <= at <= t[-1] + 3.6e12:
        raise LookupError(f"No stored wind for {when}")
    return float(np.interp(at, t, met["u10"])), float(np.interp(at, t, met["v10"]))


def solver_for(shape: tuple[int, int], dx_m: float, dy_m: float, pollutant: str = "no2") -> ImprovedPhysicsSolver:
    return ImprovedPhysicsSolver(*shape, dx_m, dy_m, PhysicsConfig.for_pollutant(pollutant, advection_order=1))


def run_from(solver: ImprovedPhysicsSolver, start: np.ndarray, t0: pd.Timestamp, hours: float, wind) -> list[np.ndarray]:
    """Fields every STEP_MIN minutes from ``t0`` (first one: ``start``). ``wind(time)`` gives (u, v) in m/s."""
    cfg, c = solver.cfg, start.astype(np.float64)
    loss = 0.0 if not math.isfinite(cfg.lifetime_h) else 1 / (cfg.lifetime_h * 3600)
    loss += (cfg.deposition_velocity_ms or 0) / cfg.mixing_height_m
    decay = math.exp(-max(loss, 1 / (MEMORY_H * 3600)) * cfg.dt_s)
    field = lambda value: np.full(c.shape, value)  # noqa: E731
    source = start - solver._step(start.astype(np.float64), *map(field, wind(t0)), cfg.dt_s, 0.0, decay)
    out, per_frame = [c.copy()], round(STEP_MIN * 60 / cfg.dt_s)
    for i in range(round(hours * 3600 / cfg.dt_s)):
        u, v = wind(t0 + pd.Timedelta(seconds=i * cfg.dt_s))
        c = solver._step(c, field(u), field(v), cfg.dt_s, source, decay)
        if (i + 1) % per_frame == 0:
            out.append(c.copy())
    return out


def between_passes(solver: ImprovedPhysicsSolver, first: np.ndarray, second: np.ndarray, t0: pd.Timestamp, wind,
                   hours: float = 24.0) -> list[np.ndarray]:
    """Fields every STEP_MIN minutes from the pass at ``t0`` to the next one, equal to the satellite at both ends."""
    frames = run_from(solver, first, t0, hours, wind)
    miss, last = second - frames[-1], len(frames) - 1
    share = [(k / last) ** 2 * (3 - 2 * k / last) for k in range(last + 1)]
    return [np.clip(f + s * miss, 0, None) for f, s in zip(frames, share)]


def day_frames(maps: dict[str, np.ndarray], day: str, met: pd.DataFrame, pass_utc_h: float, dx_m: float, dy_m: float,
               pollutant: str = "no2") -> list[np.ndarray]:
    """The 48 half-hourly fields of ``day`` (00:00 to 23:30 UTC). ``maps``: daily maps by date, each valid at the
    satellite pass (``pass_utc_h``); needs ``day`` and uses the day before and after when they are there."""
    d = pd.Timestamp(day)
    key = lambda k: str((d + pd.Timedelta(days=k)).date())  # noqa: E731
    today = maps[key(0)]
    solver = solver_for(today.shape, dx_m, dy_m, pollutant)
    at = round(pass_utc_h * 60 / STEP_MIN)  # frame of the pass
    passed = d + pd.Timedelta(minutes=at * STEP_MIN)
    wind = lambda t: wind_at(met, t)  # noqa: E731
    before = between_passes(solver, maps.get(key(-1), today), today, passed - pd.Timedelta(days=1), wind)
    if key(1) in maps:
        after = between_passes(solver, today, maps[key(1)], passed, wind)
    else:
        after = run_from(solver, today, passed, 24, wind)
    return before[48 - at:48] + after[:48 - at]
