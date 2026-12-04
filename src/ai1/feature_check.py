"""Phase 1.2 check: do the new feature groups improve the PoC model? (ablation on the 5-route sample)

    python -m src.ai1.feature_check              # writes data/interim/ai1_phase1_2/<name>/ablation*.parquet

Same split, target and settings as the proof of concept (src/ai1/poc.py). The LightGBM median model is trained with
the PoC features, then with each new group added, then with all groups; scored on 2025 against B0 (timetable) and
B1 time (historical travel-time lookup). The no-history version (no segment id) is also scored on held-out routes.
"""
from __future__ import annotations

import argparse
import gc
import time

import lightgbm as lgb
import numpy as np
import polars as pl

from src.ai1 import poc
from src.ai1.features import OUT as FEATURE_DIR, WORK

CALENDAR = ["is_holiday", "near_holiday", "school_day", "school_vacation", "marathon_day", "days_to_christmas"]
WEATHER = ["temp_c", "precip_mm", "precip_3h_mm", "precip_day_mm", "raining", "snowing", "snow_24h", "heavy_precip",
           "fog", "thunder", "visibility_km", "wind_ms", "freezing"]
SEGMENT = ["stop_density_per_km", "rel_position", "route_type_code"]
RECENT = ["r28_sdh_act", "r28_sdh_n", "r28_seg_ratio", "r7_seg_ratio", "r28_route_ratio", "r1_route_ratio", "r28_sdh_vs_sched"]
ROAD = ["road_major", "road_secondary", "road_tertiary", "road_minor", "road_busway", "road_bus_lane", "road_oneway",
        "road_lanes", "road_speed_kmh", "signals_per_km", "crossings_per_km", "stop_signs_per_km"]
GROUPS = {"calendar": CALENDAR, "weather": WEATHER, "segment": SEGMENT, "road": ROAD, "recent": RECENT}
ROUTE_TYPES = {"frequent": 0, "local": 1, "commuter": 2, "other": 3}


def load(name: str) -> pl.DataFrame:
    """The feature table with the PoC columns plus all new features, compact types, date-sorted."""
    new = [c for g in GROUPS.values() for c in g if c != "route_type_code"] + ["route_type"]
    files = sorted((FEATURE_DIR / name).glob("month=*/features.parquet"))
    one = lambda f: (pl.scan_parquet(f).select([c for c in poc.COLUMNS if c != "merged_tps"] + ["merged_tps"] + new)
        .with_columns(pl.col("segment_id", "day_type", "gtfs_route_id").cast(pl.Categorical),
                      pl.col("dist_m", "tt_kmh", *[c for c in WEATHER if c in ("temp_c", "precip_mm", "precip_3h_mm",
                             "precip_day_mm", "visibility_km", "wind_ms")]).cast(pl.Float32),
                      pl.col("n_stops_between").cast(pl.Int16),
                      route_type_code=pl.col("route_type").replace_strict(ROUTE_TYPES, default=3, return_dtype=pl.Int8),
                      month=pl.col("service_date").dt.month().cast(pl.Int8),
                      weekday=pl.col("service_date").dt.weekday().cast(pl.Int8),
                      day_type_code=pl.col("day_type").replace_strict({"Weekday": 0, "Saturday": 1, "Sunday": 2},
                                                                      return_dtype=pl.Int8),
                      tt_band=pl.sum_horizontal([(pl.col("tt_kmh") > b).cast(pl.Int8) for b in poc.TT_BANDS]).cast(pl.Int8),
                      ratio=(pl.col("act_run_s") / pl.col("sched_run_s")).cast(pl.Float32))
        .drop("route_type").collect())
    d = pl.concat([one(f) for f in files], rechunk=False)
    if not d["service_date"].is_sorted():
        d = d.sort("service_date")
    return d.with_columns(segment_code=pl.col("segment_id").to_physical().cast(pl.Int32))


def fit_median(train: pl.DataFrame, val: pl.DataFrame, feats: list[str]) -> lgb.Booster:
    cats = [c for c in feats if c in poc.CATEGORICAL]
    tr = train.sample(min(poc.TRAIN_ROWS, train.height), seed=poc.SEED)
    va = val.sample(min(poc.VAL_ROWS, val.height), seed=poc.SEED)
    dtr = lgb.Dataset(poc._matrix(tr, feats), tr["act_run_s"].to_numpy(), feature_name=feats, categorical_feature=cats)
    dva = lgb.Dataset(poc._matrix(va, feats), va["act_run_s"].to_numpy(), feature_name=feats, categorical_feature=cats,
                      reference=dtr)
    del tr, va
    return lgb.train({**poc.PARAMS, "num_threads": 6, "objective": "quantile", "alpha": 0.5, "metric": "quantile"}, dtr, 2000,
                     valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])


def predict(m: lgb.Booster, d: pl.DataFrame, feats: list[str], chunk: int = 500_000) -> np.ndarray:
    """Predict in chunks, so the float matrix of a large table never sits in memory at once."""
    return np.concatenate([m.predict(poc._matrix(d.slice(i, chunk), feats), num_iteration=m.best_iteration)
                           for i in range(0, d.height, chunk)])


def _pick(f: pl.DataFrame, keep: pl.Expr, n: int) -> pl.DataFrame:
    """A random sample of at most n rows where `keep` holds, gathered without copying the whole table first."""
    idx = np.flatnonzero(f.select(keep).to_series().to_numpy())
    idx = np.sort(np.random.default_rng(poc.SEED).permutation(idx)[:n])
    return f[idx]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default="segments_sample5")
    a = ap.parse_args(argv)
    t0 = time.time()
    d = load(a.name)
    train, val, test = poc.splits(d)
    print(f"loaded {d.height:,} rows ({time.time() - t0:.0f}s)", flush=True)
    base = test.select("act_run_s", "dist_m", "is_last", "gtfs_route_id", "precip_mm", "snowing", "snow_24h")
    b = poc.baselines(train, test).select("B0", "B1_time")
    preds = {}
    variants = {"PoC features": poc.FEATURES_HIST}
    for g, cols in GROUPS.items():
        variants[f"+ {g}"] = poc.FEATURES_HIST + cols
    variants["+ all groups"] = poc.FEATURES_HIST + [c for cols in GROUPS.values() for c in cols]
    importance = None
    for k, feats in variants.items():
        m = fit_median(train, val, feats)
        preds[k] = predict(m, test, feats)
        print(f"{k}: {m.best_iteration} trees ({time.time() - t0:.0f}s)", flush=True)
        if k == "+ all groups":
            importance = pl.DataFrame({"feature": feats, "gain": m.feature_importance("gain")}).with_columns(
                share=pl.col("gain") / pl.col("gain").sum()).sort("gain", descending=True)
        del m; gc.collect()
    res = pl.concat([base, b, pl.DataFrame(preds)], how="horizontal")
    part = pl.when(pl.col("is_last")).then(pl.lit("last segment")).otherwise(pl.lit("mid-route")).alias("part")
    methods = ["B0", "B1_time", *variants]
    overall = poc.scores(res, methods).with_columns(vs_B1_time=pl.col("mae_s") / res.select(
        (pl.col("B1_time") - pl.col("act_run_s")).abs().mean()).item() - 1)
    by_part = poc.scores(res.with_columns(part), methods, ["part"])
    by_route = poc.scores(res, methods, ["gtfs_route_id"])
    wx = (pl.when(pl.col("snowing") | pl.col("snow_24h")).then(pl.lit("snow (now or last 24 h)"))
            .when(pl.col("precip_mm") >= 2.5).then(pl.lit("heavy rain (>= 2.5 mm/h)"))
            .when(pl.col("precip_mm") > 0).then(pl.lit("light rain")).otherwise(pl.lit("dry")).alias("weather"))
    by_weather = poc.scores(res.with_columns(wx), methods, ["weather"])

    out = WORK / a.name
    for k, t in {"ablation_overall": overall, "ablation_by_part": by_part, "ablation_by_route": by_route,
                 "ablation_by_weather": by_weather, "ablation_importance": importance}.items():   # before the loop
        t.with_columns(pl.col(pl.Categorical).cast(pl.String)).write_parquet(out / f"{k}.parquet")
    del res, preds; gc.collect()

    # no-history version on held-out routes: PoC features vs + all groups except segment id history
    # "new route": no history of any kind; "route not in training, live data": its own last weeks are known
    nohist_new = poc.FEATURES_NOHIST + CALENDAR + WEATHER + SEGMENT
    HELD = {"no-history, PoC features": poc.FEATURES_NOHIST, "new route: + calendar, weather, segment": nohist_new,
            "new route: + calendar, weather, segment, road": nohist_new + ROAD,
            "unseen route with live data: + all incl. recent": nohist_new + ROAD + RECENT}
    nohist_all = HELD["unseen route with live data: + all incl. recent"]
    need = sorted(set(nohist_all) | {"act_run_s", "dist_m", "gtfs_route_id"})
    routes = sorted(d["gtfs_route_id"].unique().cast(pl.String))
    train, val, test = train.select(need), val.select(need), test.select(need)
    del d; gc.collect()
    loro = []
    for r in routes:
        other = pl.col("gtfs_route_id").cast(pl.String) != r
        tr, va, te = _pick(train, other, poc.TRAIN_ROWS), _pick(val, other, poc.VAL_ROWS), test.filter(~other)
        row = te.select("act_run_s", "dist_m", "gtfs_route_id").with_columns(B0=te["sched_run_s"].cast(pl.Float64))
        for k, feats in HELD.items():
            m = fit_median(tr, va, feats)
            row = row.with_columns(pl.Series(k, predict(m, te, feats)))
        loro.append(row)
        print(f"held-out route {r} ({time.time() - t0:.0f}s)", flush=True)
        del tr, va, te; gc.collect()
    loro = pl.concat(loro)
    held = poc.scores(loro, ["B0", *HELD])
    held_route = poc.scores(loro, ["B0", *HELD], ["gtfs_route_id"])

    for k, t in {"ablation_overall": overall, "ablation_by_part": by_part, "ablation_by_route": by_route,
                 "ablation_by_weather": by_weather, "ablation_heldout": held, "ablation_heldout_by_route": held_route,
                 "ablation_importance": importance}.items():
        t = t.with_columns(pl.col(pl.Categorical).cast(pl.String))
        t.write_parquet(out / f"{k}.parquet")
        print(f"\n== {k}\n{t}")
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
