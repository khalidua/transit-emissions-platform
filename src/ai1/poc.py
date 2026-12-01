"""AI 1 proof of concept: baselines and a first LightGBM model on the 5-route sample.

    python -m src.ai1.poc                      # segments_sample5, writes data/interim/ai1_poc/
    python -m src.ai1.poc --name segments      # any segment table (all routes: needs more memory)

Target: the actual run time of a segment (seconds), as Phase 1.0 recommends (the speed factor shifts whenever MBTA
revises a timetable). Every method predicts seconds; errors are also reported in km/h.

Split by time (implementation plan, Phase 2.1): train Jan 2022 - Jun 2024, validation Jul - Dec 2024, test 2025.

Methods
    B0       timetable: the scheduled run time (what gtfs2emis uses today)
    B1 ratio scheduled time / median speed factor of the segment x day type x hour in training (the plan's B1)
    B1 time  median actual time of the segment x day type x hour in training (Phase 1.0's better B1)
    B2       generic lookup with no segment history: scheduled time x median (actual / scheduled) by last-segment
             flag, timetable-speed band, day type and hour
    LGBM     LightGBM quantile regression (10th, 50th, 90th percentile) on the segment table's own columns;
             the 50th is the prediction, 10th-90th the range. "history" version knows the segment id; "no-history"
             version does not and is tested on routes it never saw (leave one route out).
Lookups need at least MIN_N training trips per key, otherwise they fall back to a coarser key, then to B0.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import date

import lightgbm as lgb
import numpy as np
import polars as pl

from src.common.provenance import INTERIM

OUT = INTERIM / "ai1_poc"
VAL_START, TEST_START = date(2024, 7, 1), date(2025, 1, 1)
MIN_N = 20
TRAIN_ROWS = 2_000_000   # LightGBM training sample (memory); validation sample for early stopping below
VAL_ROWS = 500_000
SEED = 7
TT_BANDS = [8.0, 12.0, 16.0, 20.0, 25.0, 30.0, 40.0]   # km/h, for B2

COLUMNS = ["segment_id", "service_date", "day_type", "hour", "gtfs_route_id", "direction_id", "seg_idx",
           "n_timepoints", "is_first", "is_last", "dist_m", "sched_run_s", "act_run_s", "tt_kmh", "n_stops_between",
           "merged_tps", "sched_1min", "half_trip_id", "sched_dep_s"]
# columns kept next to the predictions for scoring and for the saved test predictions
SCORE_COLS = ["service_date", "segment_id", "gtfs_route_id", "half_trip_id", "seg_idx", "sched_dep_s", "day_type", "hour",
              "is_last", "dist_m", "sched_run_s", "act_run_s"]
FEATURES_NOHIST = ["hour", "day_type_code", "month", "weekday", "is_first", "is_last", "dist_m", "sched_run_s",
                   "tt_kmh", "n_stops_between", "seg_idx", "n_timepoints", "merged_tps"]
FEATURES_HIST = FEATURES_NOHIST + ["segment_code", "direction_id"]
CATEGORICAL = ["segment_code", "day_type_code"]
QUANTILES = {"p10": 0.10, "p50": 0.50, "p90": 0.90}


# ---------------------------------------------------------------- data
def load(name: str) -> pl.DataFrame:
    """The segment table with compact types (strings as categoricals, 32-bit floats), sorted by date so the
    train / validation / test splits are zero-copy slices (see `splits`). About 50 bytes per row."""
    files = sorted((INTERIM / "ai1_phase1_1" / name).glob("month=*/segments.parquet"))
    one = lambda f: (pl.scan_parquet(f)
           .select(COLUMNS)
           .with_columns(pl.col("segment_id", "day_type", "gtfs_route_id").cast(pl.Categorical),
                         pl.col("dist_m", "tt_kmh").cast(pl.Float32),
                         pl.col("n_stops_between").cast(pl.Int16),
                         month=pl.col("service_date").dt.month().cast(pl.Int8),
                         weekday=pl.col("service_date").dt.weekday().cast(pl.Int8),
                         day_type_code=pl.col("day_type").replace_strict({"Weekday": 0, "Saturday": 1, "Sunday": 2},
                                                                         return_dtype=pl.Int8),
                         tt_band=pl.sum_horizontal([(pl.col("tt_kmh") > b).cast(pl.Int8) for b in TT_BANDS]).cast(pl.Int8),
                         ratio=(pl.col("act_run_s") / pl.col("sched_run_s")).cast(pl.Float32))
           .collect())
    d = pl.concat([one(f) for f in files], rechunk=False)   # month by month, no rechunk copy: low peak memory
    if not d["service_date"].is_sorted():   # monthly files are already in date order; sorting doubles peak memory
        d = d.sort("service_date")
    return d.with_columns(segment_code=pl.col("segment_id").to_physical().cast(pl.Int32))


def splits(d: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Train / validation / test as slices of the date-sorted table (no copies)."""
    dates = d["service_date"]
    a, b = dates.search_sorted(VAL_START), dates.search_sorted(TEST_START)
    return d.slice(0, a), d.slice(a, b - a), d.slice(b)


# ---------------------------------------------------------------- lookups
def _packed_key(keys: list[str], frames: list[pl.DataFrame]) -> pl.Expr:
    """One Int64 key from several columns (categoricals by their codes), so group_by/join stay cheap in memory."""
    def phys(c):
        if frames[0].schema[c] == pl.String:     # plain strings: categorical codes (global, shared by both frames)
            return pl.col(c).cast(pl.Categorical).to_physical().cast(pl.Int64)
        return pl.col(c).to_physical().cast(pl.Int64)
    key = pl.lit(0, pl.Int64)
    for c in keys:
        span = max(int(f.select(phys(c).max()).item() or 0) for f in frames) + 2
        key = key * span + phys(c).fill_null(-1) + 1
    return key


def lookup(train: pl.DataFrame, target: pl.DataFrame, levels: list[list[str]], value: pl.Expr,
           min_n: int = MIN_N) -> tuple[pl.Series, pl.Series]:
    """Median of `value` per key in `train`, joined to `target`; levels are tried from finest to coarsest.
    Returns (value or null, level index used or null)."""
    vals, lvl = pl.Series([None] * target.height, dtype=pl.Float64), pl.Series([None] * target.height, dtype=pl.Int8)
    for i, keys in enumerate(levels):
        k = _packed_key(keys, [train, target])
        t = (train.select(_k=k, _v=value).group_by("_k").agg(pl.col("_v").median(), _n=pl.len())
                  .filter(pl.col("_n") >= min_n).drop("_n"))
        j = target.select(_k=k).join(t, on="_k", how="left", maintain_order="left")["_v"]
        take = vals.is_null() & j.is_not_null()
        vals = pl.select(pl.when(take).then(j).otherwise(vals)).to_series()
        lvl = pl.select(pl.when(take).then(pl.lit(i, pl.Int8)).otherwise(lvl)).to_series()
    return vals, lvl


SEG_LEVELS = [["segment_id", "day_type", "hour"], ["segment_id", "day_type"], ["segment_id"]]
B2_LEVELS = [["is_last", "tt_band", "day_type", "hour"], ["is_last", "tt_band", "day_type"], ["is_last", "tt_band"], ["is_last"]]


def baselines(train: pl.DataFrame, target: pl.DataFrame) -> pl.DataFrame:
    """Columns B0, B1_ratio, B1_time, B2 (seconds) and b1_level (which lookup level B1 time used; null = no history)."""
    sched = target["sched_run_s"].cast(pl.Float64)
    f, _ = lookup(train, target, SEG_LEVELS, pl.col("sched_run_s") / pl.col("act_run_s"))
    t, lvl = lookup(train, target, SEG_LEVELS, pl.col("act_run_s").cast(pl.Float64))
    r, _ = lookup(train, target, B2_LEVELS, pl.col("ratio"))
    return pl.DataFrame({"B0": sched, "B1_ratio": (sched / f).fill_null(sched), "B1_time": t.fill_null(sched),
                         "B2": (sched * r).fill_null(sched), "b1_level": lvl})


# ---------------------------------------------------------------- LightGBM
PARAMS = dict(learning_rate=0.08, num_leaves=127, min_data_in_leaf=200, feature_fraction=0.9, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, max_cat_to_onehot=8, cat_smooth=20, verbose=-1, seed=SEED, num_threads=12)


def _matrix(d: pl.DataFrame, feats: list[str]) -> np.ndarray:
    return d.select([pl.col(c).cast(pl.Float32) for c in feats]).to_numpy()


def fit_quantiles(train: pl.DataFrame, val: pl.DataFrame, feats: list[str], rounds: int = 2000) -> dict:
    """One LightGBM model per quantile, early-stopped on the validation sample. Returns {name: booster}."""
    cats = [c for c in feats if c in CATEGORICAL]
    tr = train.sample(min(TRAIN_ROWS, train.height), seed=SEED)
    va = val.sample(min(VAL_ROWS, val.height), seed=SEED)
    dtr = lgb.Dataset(_matrix(tr, feats), tr["act_run_s"].to_numpy(), feature_name=feats, categorical_feature=cats)
    dva = lgb.Dataset(_matrix(va, feats), va["act_run_s"].to_numpy(), feature_name=feats, categorical_feature=cats,
                      reference=dtr)
    del tr, va
    dtr.construct(); dva.construct()   # binned copies only; the float matrices are freed
    models = {}
    for name, a in QUANTILES.items():
        t0 = time.time()
        models[name] = lgb.train({**PARAMS, "objective": "quantile", "alpha": a, "metric": "quantile"}, dtr, rounds,
                                 valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
        print(f"  {name}: {models[name].best_iteration} trees, {time.time() - t0:.0f}s", flush=True)
    return models


def predict(models: dict, d: pl.DataFrame, feats: list[str], prefix: str) -> pl.DataFrame:
    x = _matrix(d, feats)
    p = {f"{prefix}_{k}": m.predict(x, num_iteration=m.best_iteration) for k, m in models.items()}
    p = pl.DataFrame(p)
    lo, mid, hi = (pl.col(f"{prefix}_{k}") for k in ("p10", "p50", "p90"))   # quantile models can cross: sort
    return p.select(pl.min_horizontal(lo, mid, hi).alias(f"{prefix}_p10"),
                    pl.concat_list(lo, mid, hi).list.sort().list.get(1).alias(prefix),
                    pl.max_horizontal(lo, mid, hi).alias(f"{prefix}_p90"))


# ---------------------------------------------------------------- metrics
def scores(d: pl.DataFrame, methods: list[str], by: list[str] | None = None) -> pl.DataFrame:
    """Per method: MAE in seconds (per segment trip), bias, length-weighted MAE in km/h, and improvement vs B0."""
    rows = []
    for m in methods:
        e = d.with_columns(err=pl.col(m) - pl.col("act_run_s"),
                           kmh_err=(pl.col("dist_m") / pl.col(m) - pl.col("dist_m") / pl.col("act_run_s")).abs() * 3.6)
        rows.append(e.group_by(by or pl.lit(1).alias("_all")).agg(
            method=pl.lit(m), segments=pl.len(), mae_s=pl.col("err").abs().mean(), bias_s=pl.col("err").mean(),
            mae_kmh_w=(pl.col("kmh_err") * pl.col("dist_m")).sum() / pl.col("dist_m").sum()))
    s = pl.concat(rows).drop("_all", strict=False)
    b0 = s.filter(pl.col("method") == "B0").select(*(by or []), b0=pl.col("mae_s"))
    s = s.join(b0, on=by, how="left") if by else s.with_columns(b0=b0["b0"][0])
    return s.with_columns(vs_B0=pl.col("mae_s") / pl.col("b0") - 1).drop("b0").sort(*(by or []), "mae_s")


def coverage(d: pl.DataFrame, prefix: str, by: list[str] | None = None) -> pl.DataFrame:
    inside = (pl.col("act_run_s") >= pl.col(f"{prefix}_p10")) & (pl.col("act_run_s") <= pl.col(f"{prefix}_p90"))
    return (d.group_by(by or pl.lit(1).alias("_all"))
             .agg(model=pl.lit(prefix), coverage_p10_p90=inside.mean(),
                  median_width_s=(pl.col(f"{prefix}_p90") - pl.col(f"{prefix}_p10")).median())
             .drop("_all", strict=False))


# ---------------------------------------------------------------- run
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="segments_sample5")
    a = ap.parse_args(argv)
    out = OUT / a.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = load(a.name)
    train, val, test = splits(d)
    routes = sorted(d["gtfs_route_id"].unique().cast(pl.String))
    d.select("segment_id", "segment_code").unique().write_parquet(out / "segment_codes.parquet")   # for the saved models
    print(f"{a.name}: train {train.height:,} / val {val.height:,} / test {test.height:,} segments "
          f"({time.time() - t0:.0f}s)", flush=True)
    part = pl.when(pl.col("is_last")).then(pl.lit("last segment")).otherwise(pl.lit("mid-route")).alias("part")

    # 1. baselines, trained on train; scored on val (train only) and test (train only, and train+val as Phase 2 will)
    res = {}
    for split, fit_on, tgt in [("val", train, val), ("test", train, test)]:
        res[split] = pl.concat([tgt.select(SCORE_COLS), baselines(fit_on, tgt)], how="horizontal")
    test_tv = baselines(pl.concat([train, val]), test).select(B1_time_trainval="B1_time")

    # 2. LightGBM with segment history
    print("LightGBM, history version:", flush=True)
    m_hist = fit_quantiles(train, val, FEATURES_HIST)
    res["test"] = pl.concat([res["test"], test_tv, predict(m_hist, test, FEATURES_HIST, "LGBM_hist")], how="horizontal")
    res["val"] = pl.concat([res["val"], predict(m_hist, val, FEATURES_HIST, "LGBM_hist")], how="horizontal")

    # 3. no-history version: leave one route out (trained on the other routes, scored on the held-out route, 2025)
    print("LightGBM, no-history version (leave one route out):", flush=True)
    loro = []
    for r in routes:
        print(f" held-out route {r}", flush=True)
        other = pl.col("gtfs_route_id").cast(pl.String) != r
        need = sorted(set(FEATURES_NOHIST) | {"act_run_s", "ratio", "tt_band", "day_type", "gtfs_route_id", "segment_id"})
        tr, va = train.select(need).filter(other), val.select(need).filter(other)
        te = test.select(sorted(set(need) | {"dist_m"})).filter(~other)
        m = fit_quantiles(tr, va, FEATURES_NOHIST)
        b = baselines(tr, te).select("B0", "B2")
        loro.append(pl.concat([te.select("gtfs_route_id", "act_run_s", "dist_m"), b,
                               predict(m, te, FEATURES_NOHIST, "LGBM_nohist")], how="horizontal"))
        del tr, va, te, m, b
        gc.collect()
    loro = pl.concat(loro)

    # 4. scores
    methods = ["B0", "B1_ratio", "B1_time", "B2", "LGBM_hist"]
    tables = {
        "val_overall": scores(res["val"], methods),
        "test_overall": scores(res["test"], methods + ["B1_time_trainval"]),
        "test_by_part": scores(res["test"].with_columns(part), methods, ["part"]),
        "test_by_route": scores(res["test"], methods, ["gtfs_route_id"]),
        "test_by_daytype": scores(res["test"], methods, ["day_type"]),
        "test_by_month": scores(res["test"].with_columns(m=pl.col("service_date").dt.strftime("%Y-%m")), methods, ["m"]),
        "test_by_hour": scores(res["test"].filter(pl.col("day_type") == "Weekday"), methods, ["hour"]),
        "test_coverage": pl.concat([coverage(res["test"], "LGBM_hist"), coverage(res["test"].with_columns(part), "LGBM_hist", ["part"])],
                                   how="diagonal_relaxed"),
        "heldout_routes_overall": scores(loro, ["B0", "B2", "LGBM_nohist"]),
        "heldout_routes_by_route": scores(loro, ["B0", "B2", "LGBM_nohist"], ["gtfs_route_id"]),
        "heldout_routes_coverage": coverage(loro, "LGBM_nohist"),
        "test_b1_history": res["test"].group_by("b1_level").agg(segments=pl.len()).with_columns(share=pl.col("segments") / pl.col("segments").sum()).sort("b1_level"),
        "feature_importance": pl.DataFrame({"feature": FEATURES_HIST,
                                            "gain": m_hist["p50"].feature_importance("gain")}).with_columns(
                                            share=pl.col("gain") / pl.col("gain").sum()).sort("gain", descending=True),
    }
    for k, t in tables.items():
        t = t.with_columns(pl.col(pl.Categorical).cast(pl.String))
        t.write_parquet(out / f"{k}.parquet")
        print(f"\n== {k}\n{t}")
    keep = [*SCORE_COLS,
            "B0", "B1_ratio", "B1_time", "B2", "LGBM_hist", "LGBM_hist_p10", "LGBM_hist_p90"]
    (res["test"].select(keep).with_columns(pl.col("segment_id", "gtfs_route_id", "day_type").cast(pl.String))
                .write_parquet(out / "test_predictions.parquet"))
    for k, m in m_hist.items():
        m.save_model(str(out / f"lgbm_hist_{k}.txt"), num_iteration=m.best_iteration)
    (out / "run.json").write_text(json.dumps({
        "name": a.name, "splits": {"train": train.height, "val": val.height, "test": test.height},
        "train_rows_lgbm": min(TRAIN_ROWS, train.height), "params": PARAMS, "min_n": MIN_N,
        "features_hist": FEATURES_HIST, "features_nohist": FEATURES_NOHIST,
        "best_iterations": {k: m.best_iteration for k, m in m_hist.items()}, "runtime_s": round(time.time() - t0)}, indent=1))
    print(f"\ndone in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
