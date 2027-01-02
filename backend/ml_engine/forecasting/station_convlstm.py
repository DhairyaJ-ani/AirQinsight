"""ConvLSTM forecast of NO2 at CPCB stations, 1 / 2 / 3 / 6 hours after their latest hourly reading.

Inputs are only what is known in real time: the last hours of readings and the readings 24 h before each target
hour, spread over a 1 km grid, plus the clock (ERA5 wind arrives days late, so it is not used). A linear
regression on the same fields gives the start and the ConvLSTM adds what the regression misses.

    python -m ml_engine.forecasting.station_convlstm train --city mumbai   # needs cache/hindcast/<city>
    python -m ml_engine.forecasting.station_convlstm predict --city mumbai # live CPCB readings -> JSON

The live forecast uses station_trees.py, which is more accurate; this model is its backup.

Run it as its own process: PyTorch and the xgboost / scikit-learn wheels each load a libomp, and together they
crash on macOS. Do not import those libraries here.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HORIZONS_H = (1, 2, 3, 6)
FRAMES_H = (3, 2, 1, 0)  # ages of the input frames
LAGS_H = (*FRAMES_H, *(24 - h for h in HORIZONS_H))
HISTORY_H = max(LAGS_H) + 1
GRID_KM = 1.0
MIN_STATIONS = 8  # fewer current readings than this give no usable field
TEST_FROM, TRAIN_UNTIL = "2026-10-01", "2026-09-25"
SEEDS = (0, 1, 2)
MODEL_DIR = Path(__file__).resolve().parents[1] / "pretrained"
NET = SimpleNamespace(seq_len=len(FRAMES_H), hidden_channels=32, num_layers=2, kernel_size=3, use_unet_encoder=True,
                      unet_channels=(16, 32), dropout=0.1, dynamic_channels=8, static_channels=3,
                      output_horizons=len(HORIZONS_H))


def _network(device: str):
    from .convlstm import ConvLSTMResidualModel

    return ConvLSTMResidualModel(NET, device=device)._model


class StationForecaster:
    """``stations``: lat, lon, mean (training-period mean, ug/m3), indexed by sensor id."""

    horizons = HORIZONS_H

    def __init__(self, stations: pd.DataFrame, device: str = "cpu"):
        import torch

        self.torch, self.device, self.stations = torch, device, stations
        kx = 111.32 * np.cos(np.radians(stations["lat"].mean()))
        col = ((stations["lon"] - stations["lon"].min()) * kx / GRID_KM + 2).round().astype(int).to_numpy()
        row = ((stations["lat"].max() - stations["lat"]) * 110.57 / GRID_KM + 2).round().astype(int).to_numpy()
        self.shape = h, w = int(row.max()) + 3, int(col.max()) + 3
        y, x = np.mgrid[:h, :w]
        # inverse-distance weights; the small nugget keeps a station's own cell at its own reading
        self.weights = self._t(1 / ((y[..., None] - row) ** 2 + (x[..., None] - col) ** 2 + 0.05)).reshape(h * w, -1)
        self.row, self.col = torch.tensor(row, device=device), torch.tensor(col, device=device)
        self.mean = ((self.weights @ self._t(stations["mean"])) / self.weights.sum(1)).reshape(h, w)
        gy, gx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
        self.static = torch.stack([self._t(gy), self._t(gx), self.mean / 30 - 1])
        self.coef, self.nets = None, []

    def _t(self, a):
        return self.torch.tensor(np.asarray(a, dtype=np.float32), device=self.device)

    def _inputs(self, readings: np.ndarray, hours: np.ndarray, at: np.ndarray, keep=None):
        """Network input and regression features for the rows ``at`` of ``readings`` (hours x stations, NaN = missing)."""
        torch, (h, w), n = self.torch, self.shape, len(at)
        past = readings[np.stack([at - lag for lag in LAGS_H], 1)]
        mask = np.isfinite(past) if keep is None else np.isfinite(past) & keep[:, None]
        value, mask = self._t(np.where(mask, past, 0)), self._t(mask)
        field = ((value @ self.weights.T) / (mask @ self.weights.T + 1e-6)).reshape(n, len(LAGS_H), h, w)
        now, logs = field[:, 3], torch.log1p(field)
        city = (value.sum(2) / mask.sum(2).clamp(min=1))[:, [3, 2]]
        clock = lambda hour: [self._t(f(hour * np.pi / 12))[:, None, None].expand_as(now) for f in (np.sin, np.cos)]  # noqa: E731
        x = torch.zeros(n, len(FRAMES_H), NET.dynamic_channels, h, w, device=self.device)
        x[:, :, 0], x[:, :, 1] = logs[:, :4] - 3, logs[:, :4] - logs[:, 3:4]
        for j, age in enumerate(FRAMES_H):
            x[:, j, 2], x[:, j, 3] = clock(hours[at] - age)
        x[:, :, 4:8] = (logs[:, 4:] - logs[:, 3:4])[:, None]
        features = []
        for k, horizon in enumerate(HORIZONS_H):
            levels = [now, field[:, 2], field[:, 1], field[:, 0], field[:, 4 + k], self.mean.expand_as(now),
                      *(city[:, j][:, None, None].expand_as(now) for j in (0, 1))]
            levels = [v / 30 for v in levels]
            times = [*clock(hours[at] + horizon), *clock(hours[at])]
            features.append(torch.stack([*levels, *times, *(levels[0] * t for t in times), *(levels[4] * t for t in times),
                                         torch.ones_like(now)], -1))
        return x, torch.stack(features, 1)[:, :, self.row, self.col], now[:, self.row, self.col]

    def _forward(self, net, readings, hours, at, keep=None):
        x, features, now = self._inputs(readings, hours, at, keep)
        change = (features * self.coef[None, :, None]).sum(-1)
        if net is not None:
            change = change + net(x, self.static.expand(len(at), -1, -1, -1))[:, :, self.row, self.col]
        return now[:, None] + 30 * change

    def predict(self, readings: np.ndarray, hours: np.ndarray, at: np.ndarray, nets=None) -> np.ndarray:
        """(len(at), horizons, stations) in ug/m3, the mean of the networks."""
        out = []
        with self.torch.no_grad():
            for i in range(0, len(at), 128):
                runs = [self._forward(net, readings, hours, at[i:i + 128]).clamp(min=0)
                        for net in (self.nets if nets is None else nets)]
                out.append(self.torch.stack(runs).mean(0).cpu().numpy())
        return np.concatenate(out)

    def save(self, path: Path, info: dict) -> None:
        self.torch.save({"stations": self.stations.rename_axis("sensor_id").reset_index().to_dict("list"), "coef": self.coef.cpu(),
                         "nets": [{k: v.cpu() for k, v in n.state_dict().items()} for n in self.nets], "info": info}, path)

    @classmethod
    def load(cls, path: Path) -> tuple["StationForecaster", dict]:
        import torch

        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(pd.DataFrame(saved["stations"]).set_index("sensor_id"))
        model.coef = saved["coef"]
        for state in saved["nets"]:
            net = _network("cpu")
            net.load_state_dict(state)
            model.nets.append(net.eval())
        return model, saved["info"]


# ---------------------------------------------------------------------------------------------------- training
STUCK_H, STUCK_SPREAD = 48, 1.5  # real air moves more than this (ug/m3, 10th to 90th percentile) within two days, even in the monsoon


def without_stuck(readings: pd.DataFrame) -> pd.DataFrame:
    """The readings without those of a sensor that hardly moved for two days: it repeats a value, it does not measure the air."""
    window = readings.rolling(STUCK_H, min_periods=STUCK_H // 2)
    flat = (window.quantile(0.9) - window.quantile(0.1)) < STUCK_SPREAD  # at the last hour of such a window
    return readings.mask(flat[::-1].rolling(STUCK_H, min_periods=1).max()[::-1].astype(bool))


def load_history(city_dir: Path, pollutant: str = "no2", highest: float = 500) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hourly readings (local hour ending x sensor) and the stations; sensors that look faulty in training are dropped."""
    folder, listed = ("openaq", "live_sensors.csv") if pollutant == "no2" else (f"openaq_{pollutant}", f"openaq_{pollutant}/sensors.csv")
    sensors = pd.read_csv(city_dir / listed).drop_duplicates("sensor_id").set_index("sensor_id")
    files, series = {}, {}
    for path in sorted((city_dir / folder).glob("sensor_*.csv.gz")):
        files.setdefault(int(path.name.split("_")[1]), []).append(path)
    for sid, paths in files.items():
        hours = pd.concat([pd.read_csv(p) for p in paths])
        hours = hours[(hours[pollutant] > 0) & (hours[pollutant] <= highest)]
        if sid in sensors.index and len(hours) >= 2000:
            start = pd.to_datetime(hours["date"])
            series[sid] = pd.Series(hours[pollutant].to_numpy(float), index=start + pd.Timedelta(hours=1)).groupby(level=0).first()
    readings = pd.DataFrame(series).asfreq("h")
    train = readings[readings.index < TRAIN_UNTIL]
    daily = train.resample("D").mean()
    ok = (daily.corrwith(daily.median(axis=1)) >= 0.3) & ((train.diff() == 0).mean() < 0.25)
    clean = without_stuck(readings)
    ok &= clean[clean.index < TRAIN_UNTIL].count() >= train.count() / 2
    readings, train = clean.loc[:, ok], clean[clean.index < TRAIN_UNTIL]
    stations = sensors.loc[readings.columns, ["name", "lat", "lon"]].assign(mean=train.loc[:, ok].mean())
    return readings, stations


def train(city: str) -> None:
    import torch

    readings, stations = load_history(Path("cache/hindcast") / city)
    values, hours = readings.to_numpy(np.float32), readings.index.hour.to_numpy()
    target = np.stack([np.vstack([values[h:], np.full((h, values.shape[1]), np.nan, np.float32)]) for h in HORIZONS_H], 1)
    usable = np.flatnonzero((np.isfinite(values).sum(1) >= MIN_STATIONS) & (np.arange(len(values)) >= HISTORY_H))
    fit = usable[readings.index[usable] < TRAIN_UNTIL]
    val_week = (fit // 168) % 6 == 5
    val, fit = fit[val_week][::4], fit[~val_week]
    test = usable[(readings.index[usable] >= TEST_FROM) & (usable + max(HORIZONS_H) < len(values))][::2]
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    model = StationForecaster(stations, device)

    xtx, xty = np.zeros((len(HORIZONS_H), 21, 21)), np.zeros((len(HORIZONS_H), 21))
    for i in range(0, len(fit), 128):
        at = fit[i:i + 128]
        _, features, now = (a.cpu().numpy() for a in model._inputs(values, hours, at))
        for k in range(len(HORIZONS_H)):
            ok = np.isfinite(target[at, k]) & np.isfinite(values[at])
            f = features[:, k][ok].astype(np.float64)
            xtx[k] += f.T @ f
            xty[k] += f.T @ ((target[at, k] - now)[ok] / 30)
    model.coef = model._t(np.stack([np.linalg.solve(a + np.eye(21), b) for a, b in zip(xtx, xty)]))

    def rmse(pred, at):
        error = np.where(np.isfinite(values[at])[:, None], pred - target[at], np.nan)
        return [round(float(np.sqrt(np.nanmean(error[:, k] ** 2))), 2) for k in range(len(HORIZONS_H))]

    epochs, per_epoch, batch = 26, 2560, 64
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = _network(device)
        torch.nn.init.zeros_(net.head[2].weight)  # start as the plain regression
        torch.nn.init.zeros_(net.head[2].bias)
        optimiser = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 2e-3, total_steps=epochs * per_epoch // batch)
        best, state = np.inf, None
        for _ in range(epochs):
            net.train()
            order = rng.choice(fit, min(per_epoch, len(fit)), replace=False)
            for i in range(0, len(order) - batch + 1, batch):
                at = order[i:i + batch]
                # hide a quarter of the stations half of the time, so the network does not lean on single sensors
                keep = rng.random((len(at), values.shape[1])) > (0.25 if rng.random() < 0.5 else 0.0)
                known = np.isfinite(target[at]) & np.isfinite(values[at])[:, None]
                loss = torch.nn.functional.smooth_l1_loss(model._forward(net, values, hours, at, keep) / 30,
                                                          model._t(np.where(known, target[at], 0)) / 30, reduction="none")
                loss = (loss * model._t(known)).sum() / model._t(known).sum()
                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimiser.step()
                schedule.step()
            net.eval()
            score = float(np.mean(rmse(model.predict(values, hours, val, [net]), val)))
            if score < best:
                best, state = score, {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(state)
        model.nets.append(net.eval())
        print(city, "seed", seed, "validation", round(best, 2), "test", rmse(model.predict(values, hours, test, [net]), test), flush=True)

    pred = model.predict(values, hours, test)
    persistence = np.repeat(values[test][:, None], len(HORIZONS_H), 1)
    info = {"city": city, "horizons_h": list(HORIZONS_H), "trained_until": TRAIN_UNTIL,
            "test_from": str(readings.index[test[0]].date()), "test_to": str(readings.index[test[-1]].date()),
            "rmse": rmse(pred, test), "rmse_last_reading": rmse(persistence, test)}
    model.save(MODEL_DIR / f"station_convlstm_{city}.pt", info)
    np.savez(Path("cache/hindcast") / city / "station_convlstm_test.npz", pred=pred, at=readings.index[test].to_numpy(), sensors=readings.columns)
    print(json.dumps(info), flush=True)


# ---------------------------------------------------------------------------------------------------- live
QUARTER = pd.Timedelta(minutes=15)


def fetch_quarters(sensor_ids, now: pd.Timestamp, highest: float = 500, days: int = 2) -> pd.DataFrame:
    """Readings of the last ``days`` days: local quarter of an hour ending x sensor. OpenAQ's own hourly means arrive 1 to 2 hours later."""
    from concurrent.futures import ThreadPoolExecutor

    from ..ingestion.openaq import OpenAQClient, fetch_quarter_hours

    client = OpenAQClient(parallel=8)
    since, until = str((now - pd.Timedelta(days=days)).date()), str((now + pd.Timedelta(days=1)).date())
    with ThreadPoolExecutor(client.parallel) as pool:  # one by one, Delhi's 50 stations take 25 s
        fetched = list(pool.map(lambda sid: fetch_quarter_hours(client, int(sid), since, until), sensor_ids))
    rows = pd.DataFrame({sid: v[(v > 0) & (v <= highest)] for sid, v in zip(sensor_ids, fetched)}, columns=list(sensor_ids))
    return rows.asfreq(QUARTER) if len(rows) else rows


def hourly_means(quarters: pd.DataFrame) -> pd.DataFrame:
    """Local hour ending x sensor. As at OpenAQ an hour needs three of its four quarters; one that is still running does not count."""
    if not len(quarters):
        return quarters
    by_hour = quarters.groupby(quarters.index.ceil("h"))
    hours = by_hour.mean().where(by_hour.count() >= 3)
    return hours.apply(lambda s: s.where(s.index <= (quarters[s.name].last_valid_index() or s.index[0])))


def fetch_recent(sensor_ids, now: pd.Timestamp, highest: float = 500, days: int = 2) -> pd.DataFrame:
    """Readings of the last ``days`` days: local hour ending x sensor."""
    return hourly_means(fetch_quarters(sensor_ids, now, highest, days))


def forecast(model: StationForecaster, info: dict, readings: pd.DataFrame, **more) -> dict:
    """Forecast from the latest hour with enough stations; ``more`` goes to ``model.predict``. Raises LookupError when there is none."""
    enough = readings.index[readings.notna().sum(axis=1) >= MIN_STATIONS]
    if not len(enough):
        raise LookupError("No hour with enough live CPCB readings.")
    issued = enough.max()
    window = readings.reindex(pd.date_range(issued - pd.Timedelta(hours=getattr(model, "history_h", HISTORY_H) - 1), issued, freq="h"))
    values = window[model.stations.index].to_numpy(np.float32)
    pred = model.predict(values, window.index.hour.to_numpy(), np.array([len(values) - 1]), **{k: f(window.index) for k, f in more.items()})[0]
    spread = info.get("spread")

    def value(k: int, j: int) -> dict:
        v = float(pred[k, j])
        margin = {} if spread is None else {"low": round(max(0.0, v - spread[k] * (10 + v)), 1), "high": round(v + spread[k] * (10 + v), 1)}
        return {"value": round(v, 1), **margin}

    return {"model": info.get("model", "ConvLSTM"), "latest_reading": issued.isoformat(), "units": "µg/m³", "accuracy": info, "stations": [
        {"sensor_id": int(sid), "name": s["name"], "lat": s["lat"], "lon": s["lon"], "value": round(float(values[-1, j]), 1),
         "horizons": [{"hours": h, "valid_at": (issued + pd.Timedelta(hours=h)).isoformat(), **value(k, j)}
                      for k, h in enumerate(model.horizons)],
         "recent": [None if np.isnan(v) else round(float(v), 1) for v in values[-HISTORY_H:, j]]}  # the last 24 hours; the last one is ``value``
        for j, (sid, s) in enumerate(model.stations.iterrows()) if np.isfinite(values[-1, j])]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["train", "predict"])
    parser.add_argument("--city", required=True)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    if args.command == "train":
        return train(args.city)
    model, info = StationForecaster.load(MODEL_DIR / f"station_convlstm_{args.city}.pt")
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    print(json.dumps(forecast(model, info, without_stuck(fetch_recent(model.stations.index, now, days=3)))))


if __name__ == "__main__":
    main()
