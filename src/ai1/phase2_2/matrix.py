"""Step 2: the training and validation samples as float32 .npy files, which LightGBM reads in batches. No 2025 rows."""
from __future__ import annotations

import json

import numpy as np
import polars as pl

from src.ai1.phase2_2.common import LAGCOLS, LAGS, OUT, STATIC, base_columns, f32, route_files

NAMES = {0: "train", 1: "val"}


def main() -> None:
    m = OUT / "matrix"
    m.mkdir(exist_ok=True)
    files = route_files()
    n = {s: int(pl.scan_parquet(files).select((pl.col("split") == s).sum()).collect().item()) for s in NAMES}
    new = lambda name, shape: np.lib.format.open_memmap(m / f"{name}.npy", mode="w+", dtype="f4", shape=shape)
    x = {s: new(f"{NAMES[s]}_static", (n[s], len(STATIC))) for s in n}
    y = {s: new(f"{NAMES[s]}_y", (n[s], 3)) for s in n}                                  # actual, timetable, B1 time
    lags = {(s, lag): new(f"{NAMES[s]}_lag{lag}", (n[s], len(LAGCOLS))) for s in n for lag in LAGS}
    pos = {0: 0, 1: 0}
    for f in files:
        d = pl.read_parquet(f)
        tables = {lag: base_columns(pl.concat([d.select("B1_time", "sched_run_s"), pl.read_parquet(OUT / f"lag{lag}" / f.name)],
                                              how="horizontal")) for lag in LAGS}
        for s in n:
            k = d["split"] == s
            a, b = pos[s], pos[s] + int(k.sum())
            pos[s] = b
            x[s][a:b], y[s][a:b] = f32(d.filter(k), STATIC), f32(d.filter(k), ["act_run_s", "B0", "B1_time"])
            for lag in LAGS:
                lags[s, lag][a:b] = f32(tables[lag].filter(k), LAGCOLS)
    assert pos == n
    (m / "meta.json").write_text(json.dumps(dict(static=STATIC, lagcols=LAGCOLS, routes=[f.stem for f in files], n_train=n[0], n_val=n[1])))
    print("routes", len(files), n)


if __name__ == "__main__":
    main()
