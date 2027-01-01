"""Simple rule, not a model: a CPCB station whose last 24 hours averaged more NO2 than the limit may stay high for the next 24.

``python -m ml_engine.report.next_day`` measures it on the hourly readings in cache/hindcast (every hour, stations of the live forecast).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .accuracy import LIMIT

DAY_HOURS = 18  # of 24, for a daily average (CPCB asks for 75 %)
MEASURED = {  # percent of warnings that came true, percent of high periods that had a warning
    "mumbai": {"right": 59, "found": 61, "period": "Feb 2025 to Dec 2026"},
    "delhi": {"right": 75, "found": 74, "period": "Feb 2025 to Dec 2026"},
}


def day_means(readings: pd.DataFrame) -> pd.DataFrame:
    """Average of the 24 hours up to each row (hours x stations); NaN with too few readings or a sensor stuck on one value."""
    last = readings.rolling(24, min_periods=DAY_HOURS)
    return last.mean().where(last.max() > last.min())


def measure(readings: pd.DataFrame) -> dict:
    now = day_means(readings)
    after = now.shift(-24)
    both = now.notna() & after.notna()
    warned, high = (now > LIMIT) & both, (after > LIMIT) & both
    hits = (warned & high).to_numpy().sum()
    return {"right": round(100 * hits / warned.to_numpy().sum()), "found": round(100 * hits / high.to_numpy().sum())}


def main() -> None:
    from ..forecasting.station_convlstm import load_history

    for city in MEASURED:
        readings, _ = load_history(Path("cache/hindcast") / city)
        print(city, measure(readings), readings.index.min(), readings.index.max())


if __name__ == "__main__":
    main()
