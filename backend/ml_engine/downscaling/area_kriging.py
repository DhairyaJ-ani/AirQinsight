"""Area-to-point kriging: a smooth fine map whose block means equal the satellite pixels.

Tested by making real satellite maps two times coarser and sharpening them back (docs/AirQ_Insight_AI_Improvements.docx): this recovers
the true pixels better than bilinear interpolation and better than the machine-learning ensemble alone, which puts
land-use detail into the column that the satellite does not see. The ensemble keeps a small share of the detail.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..grid import block_mean, upsample_bilinear

RANGE_CELLS = 3.0  # correlation length of the column, in satellite pixels
NUGGET = 0.003
SUB = 4  # points per satellite pixel side that stand for its area


@lru_cache(maxsize=8)
def _weights(h: int, w: int, factor: int) -> np.ndarray:
    """(fine cells, satellite pixels) weights; each row sums to one."""
    offset = (np.arange(SUB) + 0.5) / SUB
    along = lambda n: (np.arange(n)[:, None] + offset).ravel()  # noqa: E731
    sy, sx = (a.ravel() for a in np.meshgrid(along(h), along(w), indexing="ij"))
    block = (np.floor(sy) * w + np.floor(sx)).astype(int)
    order = np.argsort(block, kind="stable")
    sy, sx = sy[order], sx[order]

    def to_blocks(y, x):
        cov = np.exp(-np.hypot(y[:, None] - sy, x[:, None] - sx) / RANGE_CELLS)
        return cov.reshape(len(y), h * w, SUB**2).mean(2)

    blocks = to_blocks(sy, sx).reshape(h * w, SUB**2, h * w).mean(1)
    fy, fx = (a.ravel() for a in np.meshgrid((np.arange(h * factor) + 0.5) / factor, (np.arange(w * factor) + 0.5) / factor, indexing="ij"))
    points = np.concatenate([to_blocks(fy[i:i + 2000], fx[i:i + 2000]) for i in range(0, len(fy), 2000)])
    inverse = np.linalg.inv(blocks + NUGGET * np.eye(h * w))
    simple = points @ inverse
    mean = inverse.sum(0) / inverse.sum()  # ordinary kriging: the map's mean is estimated, not assumed
    return simple + (1 - simple.sum(1, keepdims=True)) * mean


def conserve(fine: np.ndarray, coarse: np.ndarray, factor: int, passes: int = 25) -> np.ndarray:
    """``fine`` without negative values and with block means equal to ``coarse``."""
    target = np.clip(coarse, 0, None)
    fine = np.clip(fine, 0, None)
    for _ in range(passes):
        fine = np.clip(fine + upsample_bilinear(target - block_mean(fine, factor), factor), 0, None)
    now = block_mean(fine, factor)  # the small remainder, as a factor so that nothing becomes negative
    scale = np.divide(target, now, out=np.ones_like(now), where=now > 1e-9)
    return fine * np.kron(scale, np.ones((factor, factor)))


def area_to_point(coarse: np.ndarray, factor: int) -> np.ndarray:
    h, w = coarse.shape
    return (_weights(h, w, factor) @ coarse.ravel()).reshape(h * factor, w * factor)


def sharpen(coarse: np.ndarray, model: np.ndarray, factor: int, detail_weight: float) -> np.ndarray:
    """Kriged column plus ``detail_weight`` of the fine detail of ``model`` (a machine-learned fine map)."""
    detail = model - area_to_point(block_mean(model, factor), factor)
    return conserve(area_to_point(coarse, factor) + detail_weight * detail, coarse, factor)
