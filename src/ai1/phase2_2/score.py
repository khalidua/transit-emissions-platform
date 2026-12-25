"""Step 5: score a split with the frozen selection; writes error sums per day, route and reporting group.

    python -m src.ai1.phase2_2.score SHARD N_SHARDS [--validation-check]
--validation-check scores the validation rows instead of 2025: `report --validation-check` must then match step 3.
"""
from __future__ import annotations

import sys
import time

import lightgbm as lgb
import numpy as np
import polars as pl

from src.ai1.eval_spec import load_spec
from src.ai1.phase2_2.common import LAGCOLS, N_RECENT, OUT, STATIC, base_columns, f32, route_files
from src.ai1.phase2_2.freeze import load_selection
from src.ai1.phase2_2.train import PARAMS, predict

METHODS = ["B0", "B1_time", "B1_ratio", "R28med", "R365med", "AI1", "CORR", "BLEND"]


def groups() -> dict[str, pl.Expr]:
    """The reporting groups of the frozen spec."""
    spec = load_spec()
    bands = {h: name for name, hours in spec["groups"]["hour_band"].items() for h in hours}
    either = lambda c, a, b: pl.when(c).then(pl.lit(a)).otherwise(pl.lit(b))
    snow = pl.col("snowing").fill_null(False) | pl.col("snow_24h").fill_null(False)
    return {"all": pl.lit("all"), "route": pl.col("gtfs_route_id"), "day_type": pl.col("day_type"), "route_type": pl.col("route_type"),
            "poc": either(pl.col("gtfs_route_id").is_in(spec["routes"]["poc_sample_routes"]), "5 PoC routes", "other routes"),
            "hour_band": pl.col("hour").replace_strict(bands, return_dtype=pl.String),
            "segment_part": either(pl.col("is_last"), "last segment", "mid-route"),
            "silver_line": either(pl.col("silver_line"), "Silver Line", "other"),
            "weather": pl.when(snow).then(pl.lit("snow")).when(pl.col("precip_mm") >= 2.5).then(pl.lit("heavy rain"))
                         .when(pl.col("precip_mm") > 0).then(pl.lit("light rain")).otherwise(pl.lit("dry"))}


def sums(methods: list[str], ranges: bool = False) -> list[pl.Expr]:
    """Per method: absolute, signed, squared, relative and distance-weighted speed error (src/ai1/metrics.py), as sums."""
    act, dist = pl.col("act_run_s"), pl.col("dist_m")
    out = [pl.len().alias("n"), pl.col("fb").sum(), dist.sum().alias("dist")]
    for m in methods:
        e = pl.col(m) - act
        out += [e.abs().sum().alias(f"abs_{m}"), e.sum().alias(f"err_{m}"), (e ** 2).sum().alias(f"sq_{m}"),
                (e.abs() / act).sum().alias(f"ape_{m}"), (3.6 * dist * (dist / pl.col(m) - dist / act).abs()).sum().alias(f"spd_{m}")]
    return out + ([pl.col("inside").sum(), pl.col("width").sum()] if ranges else [])


def main(argv: list[str]) -> None:
    t0, check = time.time(), "--validation-check" in argv
    shard, n = map(int, argv[:2])
    sel, g, threads = load_selection(), groups(), PARAMS["num_threads"]
    models = {f[:-4]: lgb.Booster(model_file=str(OUT / "models" / f)) for f in sel["models"]}
    (OUT / "scores").mkdir(exist_ok=True)
    out = []
    for f in sorted(route_files(), key=lambda p: -p.stat().st_size)[shard::n]:
        full = pl.read_parquet(f)
        k = full["split"] == (1 if check else 2)
        d = full.filter(k)
        if d.height == 0:
            continue
        x, act = f32(d, STATIC), d["act_run_s"].cast(pl.Float64).to_numpy()
        meta = d.select("service_date", "act_run_s", "dist_m", **{f"g_{name}": e for name, e in g.items()})
        for lag in map(int, sel["ages"]):
            t = base_columns(pl.concat([d.select("B1_time", "sched_run_s"), pl.read_parquet(OUT / f"lag{lag}" / f.name).filter(k)], how="horizontal"))
            z, base = f32(t, LAGCOLS), t["base"].to_numpy()
            p = lambda name, cols=len(LAGCOLS): predict(models[f"lag{lag}_{name}"], x, z[:, :cols], threads=threads)
            direct, corr, w = p("AI1", N_RECENT), np.maximum(1.0, base + p("CORR")), sel["ages"][str(lag)]["blend_w"]
            r = meta.with_columns(d["B0"], d["B1_time"], d["B1_ratio"], R28med=t["base"], R365med=t["R365_median"].cast(pl.Float64).fill_null(d["B1_time"]),
                                  AI1=pl.Series(direct), CORR=pl.Series(corr), BLEND=pl.Series(w * direct + (1 - w) * base),
                                  fb=t["base_fallback"].cast(pl.Float64))
            if lag == 0:
                q = np.sort(np.stack([base + p("CORR_p10"), corr, base + p("CORR_p90")]), axis=0)
                r = r.with_columns(inside=pl.Series(((act >= q[0]) & (act <= q[2])).astype(float)), width=pl.Series(q[2] - q[0]))
            out += [r.group_by("service_date", value=pl.col(f"g_{name}")).agg(sums(METHODS, lag == 0))
                     .with_columns(group=pl.lit(name), lag=pl.lit(lag), src=pl.lit(f.stem)) for name in g]
        print(f"{f.stem}: {d.height:,} ({time.time() - t0:.0f}s)", flush=True)
    pl.concat(out, how="diagonal").write_parquet(OUT / "scores" / f"{'valcheck' if check else 'part'}{shard}of{n}.parquet")


if __name__ == "__main__":
    main(sys.argv[1:])
