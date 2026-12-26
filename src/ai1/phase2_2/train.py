"""Step 3: fit the direct model (AI1) and the correction model (CORR), and choose per data age on validation. No 2025 rows.

CORR = rolling 28-day median + LightGBM median of (actual - rolling median). At age 0 also its 10th / 90th percentiles.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np

from src.ai1 import poc
from src.ai1.phase2_2.common import BASE, LAGCOLS, N_RECENT, OUT, PLAN, STATIC

PARAMS = {**poc.PARAMS, "num_threads": int(os.environ.get("LGB_THREADS", 7)), "force_col_wise": True,
          "objective": "quantile", "metric": "quantile"}


class Rows(lgb.Sequence):
    """Rows of two .npy files side by side, read from disk in batches so the float matrix never sits in memory."""
    batch_size = 100_000

    def __init__(self, static, lag, index=None):
        self.static, self.lag, self.index = static, lag, index

    def __len__(self):
        return len(self.static) if self.index is None else len(self.index)

    def __getitem__(self, i):
        i = i if self.index is None else self.index[i]
        return np.concatenate([self.static[i], self.lag[i]], axis=-1).astype(np.float64)


def load(name: str) -> np.ndarray:
    return np.load(OUT / "matrix" / f"{name}.npy", mmap_mode="r")


TREE_BLOCK = 50         # trees per predict call: a block fits in the processor cache, which makes models of ~1,000 trees about 7 times faster


def predict(model: lgb.Booster, static: np.ndarray, lag: np.ndarray, chunk: int = 50_000, threads: int | None = None) -> np.ndarray:
    """Predictions in chunks of rows and blocks of trees; the sum over the blocks equals one normal predict call."""
    kw = {} if threads is None else {"num_threads": threads}
    trees = model.best_iteration if model.best_iteration > 0 else model.num_trees()
    out = np.zeros(len(static))
    for i in range(0, len(static), chunk):
        x = np.hstack([static[i:i + chunk], lag[i:i + chunk]])
        for t in range(0, trees, TREE_BLOCK):
            out[i:i + chunk] += model.predict(x, start_iteration=t, num_iteration=min(TREE_BLOCK, trees - t), **kw)
    return out


def early_stopping_rows(n: int) -> np.ndarray:
    return np.sort(np.random.default_rng(poc.SEED).permutation(n)[:PLAN["samples"]["early_stopping_rows"]])


def fit(lag: int, k: int, label_train: np.ndarray, label_val: np.ndarray, objectives: dict[str, dict], save) -> dict[str, lgb.Booster]:
    """One model per entry of `objectives` (extra LightGBM settings), on the static inputs and the first `k` lag inputs."""
    feats = STATIC + LAGCOLS[:k]
    cats = [c for c in feats if c in poc.CATEGORICAL]
    es = early_stopping_rows(len(label_val))
    first = {**PARAMS, **next(iter(objectives.values()))}
    tr = lgb.Dataset(Rows(load("train_static"), load(f"train_lag{lag}")[:, :k]), label_train, feature_name=feats, categorical_feature=cats, params=first)
    va = lgb.Dataset(Rows(load("val_static"), load(f"val_lag{lag}")[:, :k], es), label_val[es], feature_name=feats, categorical_feature=cats,
                     reference=tr, params=first)
    models = {}
    for name, extra in objectives.items():
        m = lgb.train({**PARAMS, **extra}, tr, 2000, valid_sets=[va], callbacks=[lgb.early_stopping(50, verbose=False)])
        path = save(name)
        path.parent.mkdir(exist_ok=True)
        m.save_model(str(path), num_iteration=m.best_iteration)
        gain = m.feature_importance("gain")
        print(path.stem, m.best_iteration, "trees", [(feats[i], round(float(gain[i] / gain.sum()), 3)) for i in np.argsort(-gain)[:6]], flush=True)
        models[name] = m
    del tr, va
    gc.collect()
    return models


def pick(actual: np.ndarray, base: np.ndarray, direct: np.ndarray, corrected: np.ndarray) -> dict:
    """Validation MAE per method, the blend weight, and the method with the lowest MAE."""
    mae = lambda p: float(np.abs(p - actual).mean())
    w = {round(float(x), 1): mae(x * direct + (1 - x) * base) for x in np.arange(0, 1.01, 0.1)}
    best = min(w, key=w.get)
    v = dict(R28med=mae(base), AI1=mae(direct), CORR=mae(corrected), BLEND=w[best])
    return dict(validation_mae=v, blend_w=best, chosen=min(v, key=v.get))


def main(argv: list[str]) -> None:
    t0 = time.time()
    yt, yv = np.array(load("train_y")), np.array(load("val_y"))
    for lag in map(int, argv):
        xv, lv = load("val_static"), load(f"val_lag{lag}")
        bt, bv = np.array(load(f"train_lag{lag}")[:, BASE]), np.array(lv[:, BASE])
        save = lambda kind: (lambda q: OUT / "models" / f"lag{lag}_{kind}{q}.txt")
        direct = predict(fit(lag, N_RECENT, yt[:, 0], yv[:, 0], {"": {"alpha": 0.5}}, save("AI1"))[""], xv, lv[:, :N_RECENT])
        q = {"": {"alpha": 0.5}, **({"_p10": {"alpha": 0.1}, "_p90": {"alpha": 0.9}} if lag == 0 else {})}
        c = {k: bv + predict(m, xv, lv) for k, m in fit(lag, len(LAGCOLS), yt[:, 0] - bt, yv[:, 0] - bv, q, save("CORR")).items()}
        c[""] = np.maximum(1.0, c[""])
        res = dict(lag=lag, **pick(yv[:, 0], bv, direct, c[""]), B0=float(np.abs(yv[:, 1] - yv[:, 0]).mean()),
                   B1_time=float(np.abs(yv[:, 2] - yv[:, 0]).mean()))
        if lag == 0:
            r = np.sort(np.stack([c["_p10"], c[""], c["_p90"]]), axis=0)
            res["validation_coverage_p10_p90"] = float(((yv[:, 0] >= r[0]) & (yv[:, 0] <= r[2])).mean())
        (OUT / f"val_lag{lag}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res), f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
