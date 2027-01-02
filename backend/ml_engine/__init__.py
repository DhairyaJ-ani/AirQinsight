"""AI/ML core engine: S5P NO2 cloud gap-filling, fine downscaling, dispersion forecasting, validation."""

import os
import sys

if sys.platform == "darwin":  # scikit-learn and LightGBM/XGBoost each bring a libomp; their worker threads together end Python (SIGSEGV)
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")

from .config import PipelineConfig  # noqa: E402

__all__ = ["NO2Pipeline", "PipelineConfig", "PipelineResult"]


def __getattr__(name: str):
    # Loaded on first use: the pipeline brings in xgboost and scikit-learn, whose libomp crashes next to PyTorch's
    # (forecasting/station_convlstm.py runs in its own process without them).
    if name in ("NO2Pipeline", "PipelineResult"):
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
