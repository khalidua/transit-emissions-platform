"""AI 1 Phase 1.1 — the segment table: one row per bus trip per timepoint-to-timepoint segment.

    python -m src.ai1.segments                                   # all routes, all months
    python -m src.ai1.segments --sample                          # routes 1, 28, 39, 66, 111 (proof of concept)
    python -m src.ai1.segments --months 2024-03 --routes 01 28   # any subset

Output (one Parquet per month, raw-file SHA-256 in the metadata):
    data/interim/ai1_phase1_1/<name>/month=YYYY-MM/segments.parquet
    data/interim/ai1_phase1_1/<name>/cleaning_log.parquet   (rows removed by each rule, per route and month)
"""
from __future__ import annotations

import argparse
import gc
import time

import polars as pl

from src.ai1 import gtfs, mbta
from src.common.provenance import INTERIM, write_parquet

OUT_ROOT = INTERIM / "ai1_phase1_1"
SAMPLE_ROUTES = ["01", "28", "39", "66", "111"]
MIN_DIST_M = 100.0               # as transport_model()
MIN_KMH, MAX_KMH = 2.0, 80.0     # as transport_model()
SILVER_LINE = {"SL1", "SL2", "SL3", "SL4", "SL5", "SLW", "743", "746_"}   # poor coverage (Phase 1.0, 5.2)
TRIP = mbta.TRIP


def drop_stops_not_in_gtfs(rows: pl.DataFrame) -> pl.DataFrame:
    """Remove timepoints whose stop is not in the GTFS feed valid that day: virtual timepoints on bridges and in
    tunnels (111 'tobin', SL1 Ted Williams Tunnel) and stop ids that changed between feeds. Their neighbours then
    form one longer segment; `tp_rank` (position in the original trip) lets make_segments count merged timepoints."""
    rows = rows.with_columns(tp_rank=pl.int_range(pl.len()).over(TRIP).cast(pl.Int16))
    known = pl.DataFrame([{"feed": f, "stop_id": s} for f in rows["feed"].unique().drop_nulls()
                          for s in gtfs.feed_stop_ids(f)])
    return rows.join(known, on=["feed", "stop_id"], how="semi")


def make_segments(rows: pl.DataFrame) -> pl.DataFrame:
    """Pair consecutive timepoints of each trip (rows are sorted by trip, time_point_order)."""
    nxt = lambda c: pl.col(c).shift(-1).over(TRIP)
    if "tp_rank" not in rows.columns:
        rows = rows.with_columns(tp_rank=pl.int_range(pl.len()).over(TRIP).cast(pl.Int16))
    return (rows.with_columns(seg_idx=(pl.int_range(pl.len()).over(TRIP)).cast(pl.Int16),
                              merged_tps=(nxt("tp_rank") - pl.col("tp_rank") - 1).cast(pl.Int8),
                              n_timepoints=pl.len().over(TRIP).cast(pl.Int16),
                              pattern=pl.col("stop_id").str.join(">").over(TRIP),   # ordered timepoint stops
                              to_stop=nxt("stop_id"), to_tp=nxt("time_point_id"), to_type=nxt("point_type"),
                              sched_end=nxt("sched_s"), act_end=nxt("act_s"))
                .filter(pl.col("to_stop").is_not_null())
                .select("service_date", "route_id", "direction_id", "half_trip_id", "pattern", "seg_idx", "n_timepoints",
                        "merged_tps", *[c for c in ("feed", "feed_exact") if c in rows.columns],
                        from_tp="time_point_id", to_tp="to_tp", from_stop="stop_id", to_stop="to_stop",
                        is_first=pl.col("point_type") == "Startpoint", is_last=pl.col("to_type") == "Endpoint",
                        sched_dep_s="sched_s", act_dep_s="act_s",
                        sched_run_s=pl.col("sched_end") - pl.col("sched_s"),
                        act_run_s=pl.col("act_end") - pl.col("act_s")))


def attach_distances(seg: pl.DataFrame) -> pl.DataFrame:
    """Add gtfs_route_id, shape_id, dist_m, n_stops_between, dist_status from each row's feed."""
    pats = seg.select("feed", "route_id", "direction_id", "pattern").unique().drop_nulls("feed")
    parts = [gtfs.distances_for_feed(f, p) for (f,), p in pats.group_by("feed", maintain_order=True)]
    pdist = (pl.concat(parts) if parts else pl.DataFrame(schema=gtfs.PATTERN_SCHEMA))
    # explode lists to one row per segment index
    ok = (pdist.filter(pl.col("status").is_in(["ok", "partial"]))
            .with_columns(seg_idx=pl.int_ranges(pl.col("dist_m").list.len()).cast(pl.List(pl.Int16)))
            .explode("dist_m", "n_stops_between", "seg_idx")
            .select("feed", "route_id", "direction_id", "pattern", "seg_idx", "dist_m", "n_stops_between",
                    "shape_id", dist_method="method"))
    seg = (seg.join(pdist.select("feed", "route_id", "direction_id", "pattern", "gtfs_route_id", dist_status="status"),
                    on=["feed", "route_id", "direction_id", "pattern"], how="left")
              .join(ok, on=["feed", "route_id", "direction_id", "pattern", "seg_idx"], how="left")
              .with_columns(dist_status=pl.when(pl.col("feed").is_null()).then(pl.lit("no_feed_for_date"))
                                          .when(pl.col("dist_m").is_null() & pl.col("dist_status").is_in(["ok", "partial"]))
                                          .then(pl.lit("segment_not_on_shape"))
                                          .otherwise("dist_status")))
    return seg


def add_derived(seg: pl.DataFrame) -> pl.DataFrame:
    wd = pl.col("service_date").dt.weekday()  # 1 = Monday
    return seg.with_columns(
        segment_id=pl.concat_str([pl.col("gtfs_route_id").fill_null(pl.col("route_id")),
                                  pl.col("direction_id").cast(pl.String), "from_tp", "to_tp"], separator="|"),
        day_type=pl.when(wd <= 5).then(pl.lit("Weekday")).when(wd == 6).then(pl.lit("Saturday")).otherwise(pl.lit("Sunday")),
        hour=((pl.col("sched_dep_s") // 3600) % 24).cast(pl.Int8),
        obs_kmh=pl.col("dist_m") / pl.col("act_run_s") * 3.6,
        tt_kmh=pl.col("dist_m") / pl.col("sched_run_s") * 3.6,
        speed_factor=pl.col("sched_run_s") / pl.col("act_run_s"),          # = observed speed / timetable speed
        sched_1min=pl.col("sched_run_s") <= 60,                             # minute rounding (Phase 1.0, 6.8)
        tt_kmh_out_of_range=~(pl.col("dist_m") / pl.col("sched_run_s") * 3.6).is_between(MIN_KMH, MAX_KMH),
        silver_line=pl.col("route_id").is_in(list(SILVER_LINE)),
    )


# cleaning rules, applied in this order; each one is logged
RULES = [
    ("missing_actual", pl.col("act_run_s").is_null()),
    ("nonpositive_time", (pl.col("sched_run_s") <= 0) | (pl.col("act_run_s") <= 0)),
    ("no_distance", pl.col("dist_m").is_null()),
    ("shorter_than_100m", pl.col("dist_m") < MIN_DIST_M),
    ("speed_out_of_range", ~pl.col("obs_kmh").is_between(MIN_KMH, MAX_KMH)),
]


def clean(seg: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    log = [seg.group_by("route_id").agg(n=pl.len()).with_columns(rule=pl.lit("segments_built"))]
    for name, bad in RULES:
        log.append(seg.filter(bad).group_by("route_id").agg(n=pl.len()).with_columns(rule=pl.lit(name)))
        seg = seg.filter(~bad)
    log.append(seg.group_by("route_id").agg(n=pl.len()).with_columns(rule=pl.lit("segments_kept")))
    return seg, pl.concat(log)


COLUMNS = ["segment_id", "service_date", "day_type", "hour", "route_id", "gtfs_route_id", "direction_id",
           "half_trip_id", "seg_idx", "n_timepoints", "merged_tps", "from_tp", "to_tp", "from_stop", "to_stop", "is_first", "is_last",
           "sched_dep_s", "act_dep_s", "sched_run_s", "act_run_s", "dist_m", "tt_kmh", "obs_kmh", "speed_factor",
           "n_stops_between", "sched_1min", "tt_kmh_out_of_range", "silver_line",
           "feed", "feed_exact", "shape_id", "dist_method"]


def build_month(month: str, path, out_dir, routes=None) -> pl.DataFrame:
    rows, row_log = mbta.read_month(path, routes)
    rows = mbta.canonical_timepoints(rows)          # 'dudly' -> 'nubn' etc., so segment_id is stable over time
    rows = rows.join(gtfs.feed_for_dates(rows["service_date"]), on="service_date", how="left")
    n = rows.height
    rows = drop_stops_not_in_gtfs(rows)
    row_log["rows_stop_not_in_gtfs"] = n - rows.height
    seg = add_derived(attach_distances(make_segments(rows)))
    no_dist = (seg.filter(pl.col("dist_m").is_null() & pl.col("act_run_s").is_not_null())
                  .group_by("route_id", "dist_status").agg(n=pl.len()).with_columns(month=pl.lit(month)))
    kept, log = clean(seg)
    kept = kept.select(COLUMNS).sort("service_date", "route_id", "half_trip_id", "seg_idx")
    feeds = sorted(kept["feed"].unique().drop_nulls().to_list())
    write_parquet(kept, out_dir / f"month={month}" / "segments.parquet",
                  raw_files=[path, *[gtfs.feed_path(f) for f in feeds]],
                  extra={"month": month, "routes": routes or "all", "rules": [r for r, _ in RULES],
                         "min_dist_m": MIN_DIST_M, "kmh_range": [MIN_KMH, MAX_KMH]})
    keys = ["rows_raw", "rows_no_trip_id", "rows_duplicate", "rows_ambiguous_trip", "rows_stop_not_in_gtfs"]
    rl = pl.DataFrame({"route_id": ["*"] * len(keys), "n": [row_log[k] for k in keys],
                       "rule": [f"timepoint_{k}" for k in keys]})
    log = pl.concat([rl, log], how="diagonal_relaxed").with_columns(month=pl.lit(month), n=pl.col("n").cast(pl.Int64))
    return log, no_dist


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--months", nargs="*", help="YYYY-MM (default: all)")
    ap.add_argument("--routes", nargs="*", help="route_id as in the arrival data, e.g. 01 28 SL1 (default: all)")
    ap.add_argument("--sample", action="store_true", help="the 5 proof-of-concept routes")
    ap.add_argument("--name", help="output folder name (default: segments, or segments_sample5 with --sample)")
    ap.add_argument("--force", action="store_true", help="rebuild months that already exist")
    a = ap.parse_args(argv)

    routes = SAMPLE_ROUTES if a.sample else a.routes
    out_dir = OUT_ROOT / (a.name or ("segments_sample5" if a.sample else "segments"))
    files = mbta.month_files()
    months = a.months or list(files)
    logs, nodist, t0 = [], [], time.time()
    for i, m in enumerate(months, 1):
        if (out_dir / f"month={m}" / "segments.parquet").exists() and not a.force:
            print(f"{m}: exists, skipped"); continue
        log, nd = build_month(m, files[m], out_dir, routes)
        logs.append(log); nodist.append(nd); gc.collect()
        k = log.filter(pl.col("rule") == "segments_kept")["n"].sum()
        b = log.filter(pl.col("rule") == "segments_built")["n"].sum()
        print(f"[{i}/{len(months)}] {m}: {k:,} of {b:,} segments kept ({time.time() - t0:.0f}s)", flush=True)
    if logs:
        _append(out_dir / "cleaning_log.parquet", pl.concat(logs), ["month", "route_id", "rule"])
        _append(out_dir / "no_distance_reasons.parquet", pl.concat(nodist), ["month", "route_id", "dist_status"])


def _append(path, new: pl.DataFrame, keys):
    if path.exists():
        old = pl.read_parquet(path)
        new = pl.concat([old.join(new.select("month").unique(), on="month", how="anti"), new], how="diagonal_relaxed")
    new.sort(keys).write_parquet(path)


if __name__ == "__main__":
    main()
