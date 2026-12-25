"""Step 1: per route, the lagged recent-behaviour inputs, rolling medians and B1 lookups for every non-held-out route.

One route in memory at a time. Writes lag{L}/{route}.parquet and rows/{route}.parquet with the same row order. `rows` is
written last, so a route counts as finished only when it exists. For data age L, day d sees only days before d - L.
"""
from __future__ import annotations

import datetime
import gc
import sys
import time

import polars as pl

from src.ai1 import feature_check as fc
from src.ai1 import poc
from src.ai1.phase2_2.common import DAY_CODES, FEATURES, KEY, LAGS, OUT, PLAN, STATIC, excluded_routes

RAW = ["segment_id", "service_date", "day_type", "hour", "gtfs_route_id", "direction_id", "seg_idx", "n_timepoints", "is_first",
       "is_last", "dist_m", "sched_run_s", "act_run_s", "tt_kmh", "n_stops_between", "merged_tps", "silver_line", "route_type",
       "precip_mm", "snowing", "snow_24h", *fc.CALENDAR, "stop_density_per_km", "rel_position", *fc.ROAD]
KEEP = list(dict.fromkeys(["split", "service_date", "segment_id", "day_type", "gtfs_route_id", "act_run_s", "B0", "B1_time", "B1_ratio",
                           "silver_line", "route_type", "precip_mm", "snowing", "snow_24h", *STATIC]))
SUMS = dict(a=pl.col("act").sum(), s=pl.col("sched").sum(), k=pl.col("n").sum())


def window(d: pl.DataFrame, by: list[str], days: int, lag: int, aggs: dict[str, pl.Expr]) -> pl.DataFrame:
    """Aggregates over days [d - lag - days, d - lag) for each (by, service_date) in `d`, which is sorted by them."""
    r = d.rolling(index_column="service_date", period=f"{days}d", offset=f"-{days + lag}d", closed="left", group_by=by).agg(**aggs)
    return r.unique(subset=[*by, "service_date"], keep="first")


def _ratio(r: pl.DataFrame, by: list[str], name: str) -> pl.DataFrame:
    return r.select(*by, "service_date", pl.when(pl.col("k") > 0).then(pl.col("a") / pl.col("s")).cast(pl.Float32).alias(name))


def b1(d: pl.DataFrame, value: pl.Expr) -> pl.Series:
    """Median of `value` in the training period, with the frozen fallbacks (at least 20 trips per key). Null = no history."""
    train, x = d.filter(pl.col("service_date") < poc.VAL_START), d.select(KEY)
    for i, k in enumerate(poc.SEG_LEVELS):
        t = train.group_by(k).agg(value.median().alias(f"_{i}"), _n=pl.len()).filter(pl.col("_n") >= poc.MIN_N).drop("_n")
        x = x.join(t, on=k, how="left", maintain_order="left")
    return x.select(pl.coalesce("_0", "_1", "_2")).to_series()


def split_code() -> pl.Expr:
    """0 = training, 1 = validation, 2 = test."""
    return (pl.when(pl.col("service_date") < poc.VAL_START).then(0).when(pl.col("service_date") < poc.TEST_START).then(1)
              .otherwise(2).cast(pl.Int8))


def lag_table(d: pl.DataFrame, q: pl.DataFrame, lag: int) -> pl.DataFrame:
    """Rolling medians and recent-behaviour inputs at data age `lag`, one row per row of `q`. `d`: all trips of one route."""
    d = d.sort(*KEY, "service_date", maintain_order=True)
    trips = d.select(*KEY, "service_date", v=pl.col("act_run_s").cast(pl.Float32))
    day = (d.group_by(*KEY, "service_date").agg(act=pl.col("act_run_s").cast(pl.Int64).sum(), sched=pl.col("sched_run_s").cast(pl.Int64).sum(),
                                                n=pl.len().cast(pl.Int64)).sort(*KEY, "service_date"))
    seg = day.group_by("segment_id", "service_date").agg(pl.col("act", "sched", "n").sum()).sort("segment_id", "service_date")
    route = day.group_by("service_date").agg(pl.col("act", "sched", "n").sum()).sort("service_date").with_columns(g=pl.lit(1))
    m28 = window(trips, KEY, 28, lag, dict(R28_median=pl.col("v").median(), R28_n=pl.len()))
    old = trips.filter(pl.col("service_date") >= poc.TEST_START - datetime.timedelta(days=lag + 366))   # 365 days: test rows only
    m365 = window(old, KEY, 365, lag, dict(R365_median=pl.col("v").median())).filter(pl.col("service_date") >= poc.TEST_START)
    sdh = window(day, KEY, 28, lag, SUMS).select(
        *KEY, "service_date", r28_sdh_act=pl.when(pl.col("k") > 0).then(pl.col("a") / pl.col("k")).cast(pl.Float32),
        r28_sdh_n=pl.col("k").cast(pl.Int32))
    j = q
    for t in (m28, m365, sdh):
        j = j.join(t, on=[*KEY, "service_date"], how="left", maintain_order="left")
    for days, name in ((28, "r28_seg_ratio"), (7, "r7_seg_ratio")):
        j = j.join(_ratio(window(seg, ["segment_id"], days, lag, SUMS), ["segment_id"], name),
                   on=["segment_id", "service_date"], how="left", maintain_order="left")
    for days, name in ((28, "r28_route_ratio"), (1, "r1_route_ratio")):
        j = j.join(_ratio(window(route, ["g"], days, lag, SUMS), ["g"], name).drop("g"), on="service_date", how="left", maintain_order="left")
    assert j.height == q.height
    return (j.with_columns(r28_sdh_vs_sched=(pl.col("r28_sdh_act") / pl.col("sched_run_s")).cast(pl.Float32))
             .select("R28_median", pl.col("R28_n").cast(pl.Float32), "R365_median", *fc.RECENT))


def route_rows(d: pl.DataFrame, codes: pl.DataFrame, share: dict = PLAN["samples"]) -> tuple[pl.DataFrame, pl.Series]:
    """All rows of one route with baselines and static inputs, and which to keep (all test rows, a sample of the others)."""
    d = d.sort(*KEY, "service_date", maintain_order=True)
    sched = d["sched_run_s"].cast(pl.Float64)
    factor = b1(d, pl.col("sched_run_s") / pl.col("act_run_s"))
    d = d.with_columns(B0=sched, B1_time=b1(d, pl.col("act_run_s").cast(pl.Float64)).fill_null(sched), B1_ratio=(sched / factor).fill_null(sched))
    d = d.join(codes.select("segment_id", "segment_code"), on="segment_id", how="left", maintain_order="left").with_columns(
        month=pl.col("service_date").dt.month().cast(pl.Int8), weekday=pl.col("service_date").dt.weekday().cast(pl.Int8),
        day_type_code=pl.col("day_type").replace_strict(DAY_CODES, return_dtype=pl.Int8),
        route_type_code=pl.col("route_type").replace_strict(fc.ROUTE_TYPES, default=3, return_dtype=pl.Int8), split=split_code(),
        _u=pl.int_range(pl.len()).shuffle(seed=share["seed"]) / pl.len())
    keep = d.select((pl.col("split") == 2) | ((pl.col("split") == 0) & (pl.col("_u") < share["train"]))
                    | ((pl.col("split") == 1) & (pl.col("_u") < share["validation"]))).to_series()
    return d, keep


def segment_codes(src: pl.LazyFrame) -> pl.DataFrame:
    p = OUT / "segment_codes.parquet"
    if not p.exists():
        (src.filter(~pl.col("gtfs_route_id").is_in(excluded_routes())).select("segment_id", "gtfs_route_id").unique()
            .collect(engine="streaming").sort("segment_id").with_row_index("segment_code")
            .with_columns(pl.col("segment_code").cast(pl.Int32)).write_parquet(p))
    return pl.read_parquet(p)


def main(argv: list[str]) -> None:
    t0 = time.time()
    for p in ("rows", *(f"lag{lag}" for lag in LAGS)):
        (OUT / p).mkdir(parents=True, exist_ok=True)
    src = pl.scan_parquet(str(FEATURES / "month=*" / "features.parquet"))
    codes = segment_codes(src)
    allowed = sorted(codes["gtfs_route_id"].drop_nulls().unique())
    if wrong := set(argv) - set(allowed):
        raise SystemExit(f"held-out, 2025-only or unknown routes: {sorted(wrong)}")
    for r in argv or allowed:
        name = f"{r.replace('/', '_')}.parquet"
        if (OUT / "rows" / name).exists():
            continue
        d, keep = route_rows(src.filter(pl.col("gtfs_route_id") == r).select(RAW).collect(), codes)
        q = d.select(*KEY, "service_date", "sched_run_s").filter(keep)
        for lag in LAGS:
            lag_table(d, q, lag).write_parquet(OUT / f"lag{lag}" / name)
            gc.collect()
        d.filter(keep).select(KEEP).write_parquet(OUT / "rows" / name)
        print(f"{r}: {d.height:,} rows, kept {int(keep.sum()):,} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
