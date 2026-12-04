"""AI 1 evaluation metrics, exactly as defined in the frozen Phase 2.0 spec (src/ai1/eval_spec.json, "metrics")."""
from __future__ import annotations

import numpy as np
import polars as pl


def mae(pred, act) -> float:
    return float(np.mean(np.abs(np.asarray(pred, float) - np.asarray(act, float))))


def rmse(pred, act) -> float:
    return float(np.sqrt(np.mean((np.asarray(pred, float) - np.asarray(act, float)) ** 2)))


def mape(pred, act) -> float:
    a = np.asarray(act, float)
    return float(np.mean(np.abs(np.asarray(pred, float) - a) / a))


def speed_mae_kmh_weighted(pred, act, dist_m) -> float:
    """sum(dist * |v_pred - v_act|) / sum(dist), with v = 3.6 * dist / time (km/h)."""
    d = np.asarray(dist_m, float)
    vp, va = 3.6 * d / np.asarray(pred, float), 3.6 * d / np.asarray(act, float)
    return float(np.sum(d * np.abs(vp - va)) / np.sum(d))


def coverage(act, p10, p90) -> float:
    a = np.asarray(act, float)
    return float(np.mean((a >= np.asarray(p10, float)) & (a <= np.asarray(p90, float))))


def improvement(mae_model: float, mae_baseline: float) -> float:
    """Negative = the model is better (e.g. -0.10 = 10% lower error)."""
    return mae_model / mae_baseline - 1


def bootstrap_improvement(df: pl.DataFrame, model: str, baseline: str, actual: str = "act_run_s",
                          day: str = "service_date", n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Improvement of `model` over `baseline` (MAE ratio - 1) with a 95% interval from resampling whole service days.
    Returns (point, low, high). The spec counts an improvement only if `high` < 0."""
    days = (df.group_by(day).agg(n=pl.len(), em=(pl.col(model) - pl.col(actual)).abs().sum(),
                                 eb=(pl.col(baseline) - pl.col(actual)).abs().sum()))
    em, eb = days["em"].to_numpy(), days["eb"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(days), size=(n, len(days)))
    boot = em[idx].sum(1) / eb[idx].sum(1) - 1
    return float(em.sum() / eb.sum() - 1), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
