"""AI 1 Phase 1.2: model-ready feature table = the Phase 1.1 segment table + five feature groups.

    python -m src.ai1.features --sample          # 5-route sample
    python -m src.ai1.features                   # all routes

Groups (implementation plan, Phase 1.2):
    Time      month, weekday, day type, hour, holiday, day next to a holiday, school day, school vacation,
              Marathon day, days to Christmas                                   (calendar_features.py)
    Weather   hourly temperature, precipitation (hour, 3 h, day so far), rain, snow (now / last 24 h), heavy
              precipitation, fog, thunder, visibility, wind, freezing           (weather.py; Logan airport)
    Segment   length, stops in between, timetable speed, stop density, position in trip, route type
              (frequent / local / commuter / other, from GTFS route_desc)
    Recent    the same segment's behaviour over the previous 28 / 7 days and the route's yesterday, computed only
              from days strictly BEFORE the row's service date (no leakage):
                r28_sdh_act   mean actual run time, same segment x day type x hour, last 28 days
                r28_sdh_n     number of trips behind it
                r28_seg_ratio actual / scheduled time, segment (all hours), last 28 days
                r7_seg_ratio  same, last 7 days
                r28_route_ratio, r1_route_ratio   route, last 28 days / yesterday
    Road      OpenStreetMap: road class shares, lanes, speed limit, one-way, bus lanes, signals / crossings / stop
              signs per km, per segment id (osm_features.py; run it first)

Output: data/features/ai1/<name>/month=YYYY-MM/features.parquet (raw-file hashes in the metadata).
Intermediate: data/interim/ai1_phase1_2/<name>/ (daily aggregates per month, recent features per route).
"""
from __future__ import annotations

import argparse
import gc
import io
import time
import zipfile
from pathlib import Path

import polars as pl

from src.ai1 import calendar_features, gtfs, weather
from src.common.provenance import INTERIM, ROOT, write_parquet

SEG_DIR = INTERIM / "ai1_phase1_1"
WORK = INTERIM / "ai1_phase1_2"
OUT = ROOT / "data" / "features" / "ai1"
KEYS = ["gtfs_route_id", "segment_id", "day_type", "hour", "service_date"]
BASE_COLUMNS = ["service_date", "segment_id", "gtfs_route_id", "route_id", "direction_id", "half_trip_id", "seg_idx",
                "n_timepoints", "is_first", "is_last", "day_type", "hour", "sched_dep_s", "dist_m", "sched_run_s",
                "act_run_s", "tt_kmh", "obs_kmh", "n_stops_between", "merged_tps", "sched_1min", "silver_line"]
ROUTE_TYPE = {"Key Bus": "frequent", "Frequent Bus": "frequent", "Local Bus": "local", "Commuter Bus": "commuter"}


def month_files(name: str) -> dict[str, Path]:
    return {p.parent.name.split("=")[1]: p for p in sorted((SEG_DIR / name).glob("month=*/segments.parquet"))}


# ---------------------------------------------------------------- recent behaviour
def daily_aggregates(name: str) -> Path:
    """Per month: sums of actual and scheduled run time and trip counts per segment x day type x hour x date."""
    out = WORK / name / "daily"
    out.mkdir(parents=True, exist_ok=True)
    for m, p in month_files(name).items():
        f = out / f"{m}.parquet"
        if f.exists() and f.stat().st_mtime > p.stat().st_mtime:
            continue
        (pl.scan_parquet(p).group_by(KEYS)
           .agg(act=pl.col("act_run_s").cast(pl.Int64).sum(), sched=pl.col("sched_run_s").cast(pl.Int64).sum(),
                n=pl.len().cast(pl.Int32))
           .collect().write_parquet(f))
    return out


def _rolling(d: pl.DataFrame, by: list[str], period: str, prefix: str, mean_act: bool = False) -> pl.DataFrame:
    """Window sums over the `period` before each date (closed='left': the row's own date is excluded)."""
    r = (d.sort(*by, "service_date")
          .rolling(index_column="service_date", period=period, closed="left", group_by=by)
          .agg(a=pl.col("act").sum(), s=pl.col("sched").sum(), k=pl.col("n").sum()))
    cols = [pl.when(pl.col("k") > 0).then(pl.col("a") / pl.col("s")).cast(pl.Float32).alias(f"{prefix}_ratio")]
    if mean_act:
        cols = [pl.when(pl.col("k") > 0).then(pl.col("a") / pl.col("k")).cast(pl.Float32).alias(f"{prefix}_act"),
                pl.col("k").cast(pl.Int32).alias(f"{prefix}_n")]
    return r.select(*by, "service_date", *cols)


def recent_features(name: str) -> Path:
    """Per route: recent-behaviour features keyed by (segment, day type, hour, date), written to one file per route."""
    daily = daily_aggregates(name)
    out = WORK / name / "recent"
    out.mkdir(parents=True, exist_ok=True)
    agg = pl.scan_parquet(daily / "*.parquet")
    routes = agg.select(pl.col("gtfs_route_id").unique()).collect()["gtfs_route_id"].drop_nulls().to_list()
    for r in routes:
        d = agg.filter(pl.col("gtfs_route_id") == r).collect()
        sdh = _rolling(d, ["segment_id", "day_type", "hour"], "28d", "r28_sdh", mean_act=True)
        seg_day = d.group_by("segment_id", "service_date").agg(pl.col("act", "sched", "n").sum())
        seg = _rolling(seg_day, ["segment_id"], "28d", "r28_seg").join(
              _rolling(seg_day, ["segment_id"], "7d", "r7_seg"), on=["segment_id", "service_date"], how="left")
        rt_day = d.group_by("service_date").agg(pl.col("act", "sched", "n").sum()).with_columns(g=pl.lit(1))
        rt = _rolling(rt_day, ["g"], "28d", "r28_route").join(_rolling(rt_day, ["g"], "1d", "r1_route"),
                                                              on=["g", "service_date"], how="left").drop("g")
        (sdh.join(seg, on=["segment_id", "service_date"], how="left").join(rt, on="service_date", how="left")
            .with_columns(gtfs_route_id=pl.lit(r)).write_parquet(out / f"{r.replace('/', '_')}.parquet"))
        del d, sdh, seg, rt
    gc.collect()
    return out


# ---------------------------------------------------------------- route type
def route_types() -> pl.DataFrame:
    """gtfs_route_id -> route_type (frequent / local / commuter / other) from GTFS routes.txt route_desc; the newest
    feed that lists the route wins."""
    seen = {}
    for f in sorted(gtfs.available_feeds(), reverse=True):
        z = zipfile.ZipFile(gtfs.feed_path(f))
        for rid, desc, rtype in pl.read_csv(io.BytesIO(z.read("routes.txt")), columns=["route_id", "route_desc", "route_type"],
                                            infer_schema=False).iter_rows():
            if rtype == "3" and rid not in seen:
                seen[rid] = ROUTE_TYPE.get(desc, "other")
    return pl.DataFrame({"gtfs_route_id": list(seen), "route_type": list(seen.values())})


# ---------------------------------------------------------------- assembly
def build(name: str, force: bool = False) -> None:
    t0 = time.time()
    recent = recent_features(name)
    print(f"recent features: {time.time() - t0:.0f}s", flush=True)
    cal = calendar_features.calendar_table()
    wx = weather.hourly_table().rename({"local_date": "wx_date", "local_hour": "wx_hour"})
    rtype = route_types()
    road_p = WORK / name / "road_features.parquet"          # from osm_features.py (optional)
    road = pl.read_parquet(road_p) if road_p.exists() else None
    out_dir = OUT / name
    raw = [*weather.files(), calendar_features.SCHOOL_CSV]
    for m, p in month_files(name).items():
        f = out_dir / f"month={m}" / "features.parquet"
        if f.exists() and not force:
            continue
        s = pl.read_parquet(p, columns=BASE_COLUMNS)
        rec = pl.scan_parquet(recent / "*.parquet").filter(
            pl.col("service_date").is_between(s["service_date"].min(), s["service_date"].max())).collect()
        s = (s.join(rec, on=KEYS, how="left")
              .join(cal, on="service_date", how="left")
              .join(rtype, on="gtfs_route_id", how="left")
              .pipe(lambda x: x.join(road, on="segment_id", how="left") if road is not None else x)
              # weather at the trip's scheduled clock time (service days run past midnight)
              .with_columns(clock=pl.col("service_date").cast(pl.Datetime("us")) + pl.duration(seconds=pl.col("sched_dep_s")))
              .with_columns(wx_date=pl.col("clock").dt.date(), wx_hour=pl.col("clock").dt.hour().cast(pl.Int8))
              .join(wx, on=["wx_date", "wx_hour"], how="left")
              .drop("clock", "wx_date", "wx_hour", "holiday_name")
              .with_columns(route_type=pl.col("route_type").fill_null("other"),
                            stop_density_per_km=(pl.col("n_stops_between").cast(pl.Float32) /
                                                 (pl.col("dist_m") / 1000)).cast(pl.Float32),
                            rel_position=(pl.col("seg_idx") / pl.col("n_timepoints")).cast(pl.Float32),
                            r28_sdh_vs_sched=(pl.col("r28_sdh_act") / pl.col("sched_run_s")).cast(pl.Float32)))
        write_parquet(s, f, raw_files=[p, *[x for x in raw if x.exists()], *([road_p] if road is not None else [])],
                      extra={"month": m, "source_table": f"ai1_phase1_1/{name}"})
        print(f"{m}: {s.height:,} rows, {s.width} columns ({time.time() - t0:.0f}s)", flush=True)
        del s, rec
        gc.collect()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--name")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    build(a.name or ("segments_sample5" if a.sample else "segments"), a.force)


if __name__ == "__main__":
    main()
