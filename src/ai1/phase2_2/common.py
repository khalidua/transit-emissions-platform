"""Paths, settings and small helpers shared by the Phase 2.2 steps."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from src.ai1 import poc
from src.ai1 import feature_check as fc
from src.ai1.eval_spec import load_spec
from src.common.provenance import INTERIM, ROOT

PLANS = Path(__file__).parent / "plans"
OUT = Path(os.environ.get("AI1_PHASE2_2_OUT", INTERIM / "ai1_phase2_2"))
FEATURES = ROOT / "data" / "features" / "ai1" / os.environ.get("AI1_FEATURE_TABLE", "segments")
PLAN = json.loads((PLANS / "plan.json").read_text())
LAGS = PLAN["data_ages_days"]
KEY = ["segment_id", "day_type", "hour"]
STATIC = poc.FEATURES_HIST + fc.CALENDAR + fc.SEGMENT + fc.ROAD           # inputs that do not depend on the data age
LAGCOLS = [*fc.RECENT, "base", "base_vs_sched", "R28_n", "base_fallback"]  # inputs that do; the direct model uses RECENT only
N_RECENT = len(fc.RECENT)
BASE = LAGCOLS.index("base")                                               # rolling 28-day median, the correction's base
DAY_CODES = {"Weekday": 0, "Saturday": 1, "Sunday": 2}
BANDS = (4, 6, 9, 14, 18, 22)                                              # upper hours of the bands used by the constants


def excluded_routes() -> list[str]:
    r = load_spec()["routes"]
    return r["heldout_routes"] + r["new_routes_2025_only"]


def f32(d: pl.DataFrame, cols: list[str]) -> np.ndarray:
    return d.select(pl.col(c).cast(pl.Float32) for c in cols).to_numpy()


def route_files() -> list[Path]:
    return sorted((OUT / "rows").glob("*.parquet"))


def base_columns(d: pl.DataFrame) -> pl.DataFrame:
    """`d` holds B1_time, sched_run_s and a lag table: add the correction's base (rolling median, else B1) and its flags."""
    return (d.with_columns(base=pl.col("R28_median").cast(pl.Float64).fill_null(pl.col("B1_time")),
                           base_fallback=pl.col("R28_median").is_null(), R28_n=pl.col("R28_n").fill_null(0))
             .with_columns(base_vs_sched=pl.col("base") / pl.col("sched_run_s")))


def hour_band() -> pl.Expr:
    return pl.sum_horizontal([(pl.col("hour") > b).cast(pl.Int8) for b in BANDS])


def cell_error(d: pl.DataFrame, pred: str, by: list[str], act: str = "act") -> float:
    """Total error: sum over cells of |sum predicted - sum actual| / sum actual. Opposite errors cancel inside a cell only."""
    t = d.group_by(by).agg(e=(pl.col(pred) - pl.col(act)).sum().abs(), a=pl.col(act).sum())
    return float(t["e"].sum() / t["a"].sum())


def choose(table: pl.DataFrame, order: list[str], metric: str = "primary", bias: str = "worst_bias",
           max_bias: float = 0.02, tolerance: float = 0.02) -> str:
    """The rule of plans/plan_bias.json: the simplest candidate within `tolerance` of the best, among those within the bias limit."""
    q = table.filter(pl.col("method").is_in(order) & (pl.col(bias).abs() <= max_bias))
    if q.height == 0:
        return "none qualifies"
    ok = set(q.filter(pl.col(metric) <= q[metric].min() * (1 + tolerance))["method"])
    return next(m for m in order if m in ok)
