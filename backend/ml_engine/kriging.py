"""Space-time kriging of cloud gaps in daily satellite maps.

A cloud hides a connected patch, so the pixels next to a hidden one are usually hidden too. A model that leans on
direct neighbours (as the Random Forest did) then has nothing to go on. Kriging uses every clear pixel of the nearby
days, weighted by how strongly values at that distance and time lag really vary together in this data set:

    log(NO2 + offset) = pixel pattern + anomaly(t, y, x)
    cov(anomaly) = day_var * exp(-dt / day_len) + local_var * exp(-d / space_len) * exp(-dt / local_len) + noise

The covariance is fitted to the data of each run. The result has an error estimate for every filled pixel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_PAIRS = 30  # pixel pairs needed for a covariance bin to count
MIN_NEAR = 60  # clear pixels wanted around a day before the time window stops growing
MAX_POINTS = 2500  # clear pixels used per day; more only cost time
PIXEL_SHRINKAGE = 2.0  # pseudo-observations pulling a rarely seen pixel's mean to the area mean


@dataclass
class SpaceTimeCovariance:
    day_var: float
    day_len: float
    local_var: float
    space_len: float
    local_len: float
    noise: float

    def __call__(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        dt = np.abs(a[:, None, 0] - b[None, :, 0])
        d = np.hypot(a[:, None, 1] - b[None, :, 1], a[:, None, 2] - b[None, :, 2])
        return (self.day_var * np.exp(-dt / self.day_len)
                + self.local_var * np.exp(-d / self.space_len) * np.exp(-dt / self.local_len))

    def to_dict(self) -> dict:
        return {k: round(float(v), 4) for k, v in self.__dict__.items()}


def _additive_mean(z: np.ndarray, clear: np.ndarray) -> tuple[float, np.ndarray]:
    """(area mean, pixel pattern) of a cube with gaps; day effects are fitted too, so cloudy days do not bias it."""
    n, h, w = z.shape
    mean, pixel, day = float(np.nanmean(z)), np.zeros((h, w)), np.zeros(n)
    for _ in range(20):
        pixel = np.nansum(z - mean - day[:, None, None], axis=0) / (clear.sum(0) + PIXEL_SHRINKAGE)
        day = np.nansum(z - mean - pixel, axis=(1, 2)) / (clear.sum((1, 2)) + PIXEL_SHRINKAGE)
    return mean, pixel


def fit_covariance(anomaly: np.ndarray, clear: np.ndarray, max_lag_days: int = 5, max_lag_px: int = 6) -> SpaceTimeCovariance:
    from scipy.optimize import least_squares

    n, h, w = anomaly.shape
    r = np.nan_to_num(np.where(clear, anomaly - anomaly[clear].mean(), 0.0))
    rows = []
    for dt in range(min(max_lag_days, n - 1) + 1):
        a, b, ca, cb = r[:n - dt], r[dt:], clear[:n - dt], clear[dt:]
        for dy in range(min(h, max_lag_px + 1)):
            for dx in range(-min(w - 1, max_lag_px), min(w - 1, max_lag_px) + 1):
                if dt == 0 and dy == 0 and dx < 0:
                    continue
                i = (slice(None), slice(0, h - dy), slice(max(0, -dx), w - max(0, dx)))
                j = (slice(None), slice(dy, h), slice(max(0, dx), w + min(0, dx)))
                pairs = int((ca[i] & cb[j]).sum())
                if pairs >= MIN_PAIRS:
                    rows.append((dt, np.hypot(dy, dx), (a[i] * b[j]).sum() / pairs, pairs))
    lag = np.array(rows, dtype=float)
    var = max(float((r[clear] ** 2).mean()), 1e-6)
    lag = lag[(lag[:, 0] > 0) | (lag[:, 1] > 0)] if len(lag) else lag
    if len(lag) < 6:  # hardly any clear pairs: typical values for daily NO2
        return SpaceTimeCovariance(0.5 * var, 3.0, 0.45 * var, 5.0, 1.0, 0.05 * var)

    def model(p):
        day_var, day_len, local_var, space_len, local_len = np.exp(p)
        return (day_var * np.exp(-lag[:, 0] / day_len)
                + local_var * np.exp(-lag[:, 1] / space_len) * np.exp(-lag[:, 0] / local_len))

    weight = np.sqrt(lag[:, 3] / lag[:, 3].max()) / var
    lo, hi = np.log([1e-4 * var, 0.3, 1e-3 * var, 0.5, 0.2]), np.log([2 * var, 20, 2 * var, 20, 20])
    start = np.log([var / 2, 4.5, var / 2, 4.0, 2.7])
    p = np.exp(least_squares(lambda q: weight * (model(q) - lag[:, 2]), start, bounds=(lo, hi)).x)
    return SpaceTimeCovariance(*p, noise=max(var - p[0] - p[2], 0.02 * var))


def krige_gaps(obs: np.ndarray, half_window: int = 4) -> tuple[np.ndarray, np.ndarray, SpaceTimeCovariance]:
    """(filled cube, standard error of each filled pixel, covariance) of ``obs`` (days, rows, columns; NaN = cloud).

    Observed pixels keep their value and have a standard error of 0."""
    clear = np.isfinite(obs)
    offset = 5.0 + max(0.0, -float(np.nanmin(obs)))  # retrieval noise makes some clean pixels slightly negative
    z = np.log(obs + offset)
    mean, pixel = _additive_mean(z, clear)
    anomaly = z - mean - pixel
    cov = fit_covariance(anomaly, clear)
    where, value = np.argwhere(clear).astype(float), anomaly[clear]
    filled, error = obs.copy(), np.zeros_like(obs)
    sill = cov.day_var + cov.local_var
    for t in range(len(obs)):
        gap = ~clear[t]
        if not gap.any():
            continue
        half = half_window
        near = np.abs(where[:, 0] - t) <= half
        while near.sum() < MIN_NEAR and half < len(obs):
            half += 3
            near = np.abs(where[:, 0] - t) <= half
        near = np.flatnonzero(near)
        if len(near) > MAX_POINTS:  # keep the days closest in time
            near = near[np.argsort(np.abs(where[near, 0] - t), kind="stable")[:MAX_POINTS]]
        o, v = where[near], value[near]
        cells = np.argwhere(gap)
        g = np.column_stack([np.full(len(cells), t), cells]).astype(float)
        k = cov(g, o)
        solved = np.linalg.solve(cov(o, o) + cov.noise * np.eye(len(o)), np.column_stack([v, np.ones(len(o)), k.T]))
        ones = solved[:, 1].sum()
        local = solved[:, 0].sum() / ones  # ordinary kriging: the mean of these days is unknown
        estimate = local + k @ (solved[:, 0] - local * solved[:, 1])
        variance = sill - np.einsum("ij,ji->i", k, solved[:, 2:]) + (1 - k @ solved[:, 1]) ** 2 / ones
        level = np.exp(estimate + mean + pixel[gap])
        filled[t][gap] = level - offset
        error[t][gap] = level * np.sqrt(np.expm1(np.clip(variance, 0, 4)))
    return filled, error, cov
