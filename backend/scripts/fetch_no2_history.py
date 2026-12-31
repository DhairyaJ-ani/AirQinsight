"""Daily Sentinel-5P NO2 and overpass wind over Mumbai on the grid of the uploaded maps, for the Analysis Agent's patterns.

    .venv/bin/python -m scripts.fetch_no2_history 2024-12-21 2026-12-20      # writes ml_engine/pretrained/no2_history_mumbai.npz

Long ranges are fetched in parallel parts. Needs the Earth Engine login and EE_PROJECT.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ml_engine.config import PipelineConfig
from ml_engine.grid import GridSpec
from ml_engine.ingestion import gee

OUT = Path(__file__).resolve().parents[1] / "ml_engine" / "pretrained" / "no2_history_mumbai.npz"
GRID = GridSpec(west=72.77, north=19.32, res=0.035, width=10, height=13)


def part(dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wind = gee.fetch_era5(dates, GRID)
    return gee.fetch_s5p(dates, GRID, PipelineConfig()), *(wind[k].reshape(len(dates), -1).mean(axis=1) for k in ("u10", "v10"))


def main(start: str, end: str) -> None:
    gee.initialize(interactive=True)
    dates = pd.date_range(start, end)
    chunks = [dates[i:i + 60] for i in range(0, len(dates), 60)]
    with ThreadPoolExecutor(4) as pool:
        no2, u10, v10 = (np.concatenate(x) for x in zip(*pool.map(part, chunks)))
    np.savez_compressed(OUT, dates=dates.strftime("%Y-%m-%d").to_numpy(dtype="U10"), no2=no2.astype("float32"),
                        u10=u10.astype("float32"), v10=v10.astype("float32"))
    print(OUT, no2.shape, f"{np.isfinite(no2).mean():.0%} of cells clear")


if __name__ == "__main__":
    main(*sys.argv[1:3])
