"""Effect on emissions: each method's times against the observed times, through the gtfs2emis factors (plans/plan_co2.json).

    python -m src.ai1.phase2_2.co2 fleet                  # MBTA bus fleet from the NTD inventory -> co2_fleet.csv
    Rscript src/ai1/phase2_2/co2_factors.R [OUT]          # fleet factors per speed band, and a check sample from emission_model()
    python -m src.ai1.phase2_2.co2 test
Needs data/interim/ntd/vehicle_inventory.parquet (built by src/ntd/io.py on the pipeline_2 and pipeline_3 branches).
"""
from __future__ import annotations

import sys

import numpy as np
import polars as pl

from src.ai1.phase2_2.average_time import ROUTE_CELL, SEGMENT_CELL
from src.ai1.phase2_2.common import OUT
from src.common.provenance import INTERIM

MIN_KMH, MAX_KMH = 2.0, 80.0                              # as transport_model()
POLLUTANTS = ["CO2", "NOx", "PM25"]
HISTORY = ["TT", "R28med", "R28mean", "CORR", "CORRxG", "MEAN"]
PAIRS = [("MEAN", "TT"), ("MEAN", "R28med"), ("MEAN", "R28mean"), ("CORR", "TT"), ("CORR", "R28med"), ("CORR", "R28mean"),
         ("CORRxG", "R28med"), ("CORRxG", "R28mean"), ("R28mean", "TT")]
NO_HISTORY = ["TT", "B2mean", "NH", "NH_MEAN_S"]
PAIRS_NO_HISTORY = [("NH", "TT"), ("NH_MEAN_S", "TT"), ("B2mean", "TT"), ("NH_MEAN_S", "B2mean")]


def fleet_shares(inventory: pl.DataFrame) -> pl.DataFrame:
    """Shares per fuel and model year. Hybrids count as diesel (gtfs2emis has no US hybrid bus); years after 2020 count as
    2020. Buses without a build year (hired coaches), gasoline and electric buses are left out."""
    fuel = pl.col("fuel_type").str.to_lowercase()
    f = (inventory.filter(pl.col("active_fleet").fill_null(0) > 0)
           .with_columns(fuel=pl.when(fuel.str.contains("compressed|cng")).then(pl.lit("CNG")).when(fuel.str.contains("diesel|hybrid")).then(pl.lit("D")),
                         model_year=pl.col("manufacture_year").cast(pl.Int64).clip(1989, 2020))
           .drop_nulls(["fuel", "model_year"]).group_by("fuel", "model_year").agg(n=pl.col("active_fleet").sum()).sort("fuel", "model_year"))
    return f.with_columns(share=pl.col("n") / pl.col("n").sum())


def emissions(dist_m: np.ndarray, seconds: np.ndarray, factors: pl.DataFrame, pollutant: str) -> np.ndarray:
    """Grams per trip segment. A speed band includes its upper limit, as in ef_usa_moves()."""
    kmh = np.clip(3.6 * dist_m / seconds, MIN_KMH, MAX_KMH)
    return factors[pollutant].to_numpy()[np.searchsorted(factors["upper"].to_numpy(), kmh, side="left")] * dist_m / 1000


def route_bootstrap(model: np.ndarray, baseline: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Change in summed error (model / baseline - 1) with a 95% interval from resampling routes."""
    i = np.random.default_rng(seed).integers(0, len(model), (n, len(model)))
    lo, hi = np.percentile(model[i].sum(1) / baseline[i].sum(1) - 1, [2.5, 97.5])
    return float(model.sum() / baseline.sum() - 1), float(lo), float(hi)


def compare(name: str, d: pl.DataFrame, methods: list[str], pairs: list[tuple[str, str]], factors: pl.DataFrame) -> tuple[list, list]:
    dist, last = d["dist_m"].cast(pl.Float64).to_numpy(), d["last"].to_numpy() == 1
    rows, tests = [], []
    for p in POLLUTANTS:
        true = emissions(dist, d["act"].to_numpy(), factors, p)
        e = {m: emissions(dist, d[m].cast(pl.Float64).to_numpy(), factors, p) for m in methods}
        z = d.select(*ROUTE_CELL, "segment_code").with_columns(a=pl.Series(true), **{m: pl.Series(v - true) for m, v in e.items()})
        per_route = {k: z.group_by(list(dict.fromkeys(["route", *by]))).agg(pl.col("a").sum(), *[pl.col(m).sum().abs() for m in e])
                          .group_by("route").agg(pl.col("a", *e).sum()).sort("route") for k, by in (("total", ROUTE_CELL), ("where", SEGMENT_CELL))}
        for m in e:
            rows.append(dict(test=name, pollutant=p, method=m, network=e[m].sum() / true.sum() - 1,
                             **{k: t[m].sum() / true.sum() for k, t in per_route.items()},
                             mid_route=e[m][~last].sum() / true[~last].sum() - 1, last_seg=e[m][last].sum() / true[last].sum() - 1))
        for m, b in pairs:
            r = dict(test=name, pollutant=p, method=m, versus=b)
            for k, t in per_route.items():
                x, lo, hi = route_bootstrap(t[m].to_numpy(), t[b].to_numpy())
                r |= {k: f"{x:+.1%} [{lo:+.1%}, {hi:+.1%}]", f"{k}_better": x < 0 and hi < 0, f"{k}_routes": f"{(t[m] < t[b]).sum()}/{t.height}"}
            tests.append(r)
    return rows, tests


def fleet() -> None:
    inv = pl.read_parquet(INTERIM / "ntd" / "vehicle_inventory.parquet").filter(
        (pl.col("ntd_id").cast(pl.String).str.zfill(5) == "10003") & (pl.col("report_year") == 2024) & pl.col("mode").is_in(["MB", "RB", "CB"]))
    f = fleet_shares(inv)
    f.write_csv(OUT / "co2_fleet.csv")
    pl.read_parquet(OUT / "co2_in_lag0.parquet").sample(20_000, seed=1).select("dist_m", "act").write_csv(OUT / "co2_parity_in.csv")
    print(f)


def test() -> None:
    factors, x = pl.read_csv(OUT / "co2_ef.csv"), pl.read_csv(OUT / "co2_parity_out.csv")
    worst = max(float(np.max(np.abs(emissions(x["dist_m"].to_numpy(), x["act"].to_numpy(), factors, p) / x[p].to_numpy() - 1))) for p in POLLUTANTS)
    print(f"largest relative difference from emission_model(): {worst:.1e}")
    if worst > 1e-9:
        raise SystemExit("the factor lookup does not match gtfs2emis")
    rows, tests = [], []
    for name, f, methods, pairs in (("0 days", "lag0", HISTORY, PAIRS), ("90 days", "lag90", HISTORY, PAIRS), ("no history", "nohist", NO_HISTORY, PAIRS_NO_HISTORY)):
        r, t = compare(name, pl.read_parquet(OUT / f"co2_in_{f}.parquet"), methods, pairs, factors)
        rows += r
        tests += t
    r, t = pl.DataFrame(rows), pl.DataFrame(tests)
    r.write_csv(OUT / "co2_results.csv"), t.write_csv(OUT / "co2_comparisons.csv")
    print(r), print(t.filter(pl.col("pollutant") == "CO2"))


if __name__ == "__main__":
    pl.Config.set_tbl_cols(20), pl.Config.set_tbl_rows(80), pl.Config.set_tbl_width_chars(220), pl.Config.set_float_precision(4), pl.Config.set_fmt_str_lengths(60)
    steps = {"fleet": fleet, "test": test}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    steps[sys.argv[1]]()
