"""Step 6: result tables and target checks from the error sums.      python -m src.ai1.phase2_2.report [--validation-check]"""
from __future__ import annotations

import sys

import polars as pl

from src.ai1 import metrics
from src.ai1.eval_spec import load_spec
from src.ai1.phase2_2.common import OUT
from src.ai1.phase2_2.freeze import load_selection
from src.ai1.phase2_2.score import METHODS

SIMPLE = ("R28med", "R365med", "B1_time")


def mae(d: pl.DataFrame, m: str) -> float:
    return d[f"abs_{m}"].sum() / d["n"].sum()


def improvement(d: pl.DataFrame, model: str, baseline: str) -> tuple[float, float, float]:
    """metrics.bootstrap_improvement (resampling service days) from day-level error sums instead of trips."""
    x = (d.group_by("service_date").agg(m=pl.col(f"abs_{model}").sum(), b=pl.col(f"abs_{baseline}").sum())
          .sort("service_date").with_columns(act_run_s=pl.lit(0.0)))
    return metrics.bootstrap_improvement(x, "m", "b")


def met(result: tuple[float, float, float], limit: float) -> bool:
    """Frozen decision rule: the point estimate reaches the limit AND the 95% interval lies below 0."""
    return result[0] <= limit and result[2] < 0


def fmt(t: tuple[float, float, float]) -> str:
    return f"{t[0]:+.1%} [{t[1]:+.1%}, {t[2]:+.1%}]"


def read(kind: str) -> pl.DataFrame:
    return pl.concat([pl.read_parquet(p) for p in sorted((OUT / "scores").glob(f"{kind}*.parquet"))], how="diagonal")


def validation_check(sel: dict) -> None:
    s = read("valcheck").filter(pl.col("group") == "all")
    worst = 0.0
    for lag, x in sel["ages"].items():
        d = s.filter(pl.col("lag") == int(lag))
        worst = max(worst, *(abs(mae(d, m) - v) for m, v in x["validation_mae"].items()))
    print(f"largest difference from step 3: {worst:.6f} s")
    if worst > 1e-3:
        raise SystemExit("the scoring code does not reproduce the validation numbers")


def main(argv: list[str]) -> None:
    sel, targets = load_selection(), load_spec()["targets"]
    if "--validation-check" in argv:
        return validation_check(sel)
    s = read("part")
    pl.Config.set_tbl_cols(30), pl.Config.set_tbl_rows(80), pl.Config.set_tbl_width_chars(230), pl.Config.set_float_precision(3)
    rows = []
    for scope in ("all", "other routes", "5 PoC routes"):
        sc = s.filter(pl.col("group") == "all") if scope == "all" else s.filter((pl.col("group") == "poc") & (pl.col("value") == scope))
        for lag, x in sel["ages"].items():
            d, c = sc.filter(pl.col("lag") == int(lag)), x["chosen"]
            e = {m: mae(d, m) for m in METHODS}
            best = min(SIMPLE, key=e.get)
            rows.append(dict(scope=scope, age=int(lag), trips=d["n"].sum(), **e, no_median=d["fb"].sum() / d["n"].sum(), chosen=c, blend_w=x["blend_w"],
                             best_simple=best, vs_best_simple=fmt(improvement(d, c, best)), vs_R28=fmt(improvement(d, c, "R28med")),
                             vs_B1=fmt(improvement(d, c, "B1_time")), vs_B1ratio=fmt(improvement(d, c, "B1_ratio")), vs_B0=fmt(improvement(d, c, "B0"))))
    t = pl.DataFrame(rows)
    t.write_csv(OUT / "test_summary.csv")
    print(t.select("scope", "age", "trips", *METHODS, "no_median"))
    print(t.select("scope", "age", "chosen", "best_simple", "vs_best_simple", "vs_R28", "vs_B1", "vs_B1ratio", "vs_B0"))
    c, g = sel["ages"]["0"]["chosen"], s.filter(pl.col("lag") == 0)
    avg = lambda col: pl.col(col).sum() / pl.col("n").sum()
    table = (g.filter(pl.col("group") != "all").group_by("group", "value")
              .agg(pl.col("n").sum(), *[avg(f"abs_{m}").alias(m) for m in ("B0", "B1_time", "R28med", c)],
                   bias=avg(f"err_{c}"), coverage=avg("inside"), width_s=avg("width"))
              .with_columns(vs_B0=pl.col(c) / pl.col("B0") - 1, vs_B1=pl.col(c) / pl.col("B1_time") - 1, vs_R28=pl.col(c) / pl.col("R28med") - 1)
              .sort("group", "value"))
    table.write_csv(OUT / "test_groups_age0.csv")
    print(table.filter(pl.col("group") != "route"))
    r = table.filter(pl.col("group") == "route")
    print("routes", r.height, {f"{c} better than {b}": int((r[c] < r[b]).sum()) for b in ("B0", "B1_time", "R28med")})
    a = g.filter(pl.col("group") == "all")
    for name, base in (("T1_primary", "B1_time"), ("T2", "B1_ratio"), ("T3", "B0")):
        i, x = improvement(a, c, base), targets[name]
        print(f"{name} vs {base}: {fmt(i)}  minimum {x['minimum']:.0%} {'met' if met(i, x['minimum']) else 'NOT met'}, "
              f"stretch {x['stretch']:.0%} {'met' if met(i, x['stretch']) else 'NOT met'}")
    cov, x = a["inside"].sum() / a["n"].sum(), targets["T4"]
    inside = lambda lim: "met" if lim[0] <= cov <= lim[1] else "NOT met"
    print(f"T4 coverage {cov:.1%}: minimum {inside(x['minimum'])}, stretch {inside(x['stretch'])}")


if __name__ == "__main__":
    main(sys.argv[1:])
