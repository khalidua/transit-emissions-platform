"""First look at the AI 2 replacement idea: does ML beat a speed curve at predicting bus fuel?

    python -m src.ai2.fuel_quick_check

Data: the HD-EMMA project's cleaned diesel samples (Chattanooga CARTA, smarttransit.ai/energy.html), one row per
stretch of road. The file has no bus ID and no date, so this is NOT the go/no-go test: it cannot check unseen buses
or days, and it uses the actual driving time, which a planner would not know.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/hdemma_carta/Diesel_Vehicles_Final_Training_Samples.csv"
OUT = ROOT / "data/interim/ai2_replacement/fuel_quick_check.csv"
URL = "https://smarttransit.ai/files/dataset/Diesel_Vehicles/Diesel_Vehicles_Final_Training_Samples.csv"
FOLDS, GROUP, BLOCK = 10, 50, 8   # contiguous folds; 50 samples (about 12 km) per scored stretch; 8 stretches per bootstrap block
PARAMS = dict(objective="l2", learning_rate=0.05, num_leaves=31, min_child_samples=50, num_threads=4, verbose=-1, seed=0)


def main() -> None:
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "fuel-quick-check/1.0"}), timeout=30) as r:
            RAW.write_bytes(r.read())
    d = pd.read_csv(RAW)
    n, y = len(d), d.Energy_Consumed.to_numpy()                      # gallons
    dist, sec = d.Distance.to_numpy(), d.TimeNeeded_in_Seconds.to_numpy()
    speed = 3.6 * dist / np.maximum(sec, 1)
    fold, group = np.arange(n) * FOLDS // n, np.arange(n) // GROUP
    base = ["Distance", "TimeNeeded_in_Seconds"]
    weather = ["precipIntensity", "temperature", "visibility"]
    roads = [c for c in d if c not in (*base, *weather, "Change_In_Elevation", "Speed_Ratio", "Jam_Factor", "Energy_Consumed")]
    sets = {"ML: distance + time": base, "ML: + hills": [*base, "Change_In_Elevation"],
            "ML: + hills + road type": [*base, "Change_In_Elevation", *roads],
            "ML: + hills + road type + weather": [*base, "Change_In_Elevation", *roads, *weather]}
    pred = {k: np.zeros(n) for k in ("Fixed fuel per km", "Speed curve", *sets)}
    for f in range(FOLDS):
        tr, te = fold != f, fold == f
        pred["Fixed fuel per km"][te] = dist[te] * y[tr].sum() / dist[tr].sum()
        b = np.digitize(speed, np.unique(np.quantile(speed[tr], np.linspace(0, 1, 17)))[1:-1])   # 16 speed bins, like MOVES
        rate = np.array([y[tr & (b == i)].sum() / dist[tr & (b == i)].sum() for i in range(b.max() + 1)])
        pred["Speed curve"][te] = dist[te] * rate[b[te]]
        for k, cols in sets.items():
            pred[k][te] = lgb.train(PARAMS, lgb.Dataset(d.loc[tr, cols], y[tr]), 250).predict(d.loc[te, cols])
    total = np.bincount(group, y)
    err = {k: np.abs(np.bincount(group, p) - total) for k, p in pred.items()}
    m = len(total) // BLOCK
    blocks = {k: e[: m * BLOCK].reshape(m, BLOCK).sum(1) for k, e in err.items()}
    pick = np.random.default_rng(1).integers(0, m, (2000, m))
    rows = []
    for k in pred:
        lo, hi = np.percentile(blocks[k][pick].sum(1) / blocks["Speed curve"][pick].sum(1) - 1, [2.5, 97.5])
        rows.append({"method": k, "error_per_sample": np.abs(pred[k] - y).sum() / y.sum(), "error_12km": err[k].sum() / total.sum(),
                     "vs_speed_curve": err[k].sum() / err["Speed curve"].sum() - 1, "ci_low": lo, "ci_high": hi})
    r = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT, index=False)
    print(f"{n:,} samples, {dist.sum() / 1000:,.0f} km, {sec.sum() / 3600:.0f} h, {y.sum():.0f} gal")
    print((r.set_index("method") * 100).round(1).to_string())


if __name__ == "__main__":
    main()
