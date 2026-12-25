"""Models that predict the average travel time, which total CO2 needs, and their comparison on 2024 data (no 2025 rows).

    python -m src.ai1.phase2_2.average_time train 0 90    # MEAN: rolling median + squared-error correction
    python -m src.ai1.phase2_2.average_time history       # Oct-Dec 2024; constants fitted on Jan-Jun 2024
    python -m src.ai1.phase2_2.average_time no-history    # 29 held-out routes, Jul-Dec 2024
Rules: plans/plan_bias.json, plan_bias_amendment.json (constants from past data only) and plan_bias_nohistory.json.
Each comparison also saves every method's predicted times for co2.py (co2_in_*.parquet).
"""
from __future__ import annotations

import datetime
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

from src.ai1 import feature_check as fc
from src.ai1 import poc
from src.ai1.eval_spec import load_spec
from src.ai1.phase2_2.common import BASE, DAY_CODES, FEATURES, LAGCOLS, OUT, STATIC, cell_error, choose, f32, hour_band, route_files
from src.ai1.phase2_2.train import PARAMS, fit, load, predict

L2 = {"objective": "l2", "metric": "l2"}
ROUTE_CELL, SEGMENT_CELL = ["route", "dt", "hour", "month"], ["segment_code", "dt", "hour"]
GROUP = ["last", "band"]                                    # one constant per last-segment flag and hour band
NOHIST = poc.FEATURES_NOHIST + fc.CALENDAR + fc.SEGMENT + fc.ROAD
HISTORY_ORDER = ["R28mean", "TTxG", "R28meanxG", "CORRxC", "CORRxG", "CORRxS", "MEAN"]      # simplest first
NOHIST_ORDER = ["TT", "TTxG", "B2mean", "NHxG", "NH_MEAN_S", "NH_MEAN"]


def scale(target: pl.DataFrame, fit_on: pl.DataFrame, src: str, by: list[str], shrink: float = 0) -> pl.Series:
    """`src` x (sum actual / sum `src`) per key, fitted on `fit_on` only; shrunk towards the overall ratio by `shrink` trips."""
    overall = fit_on["act"].sum() / fit_on[src].sum()
    if not by:
        return target[src] * overall
    t = fit_on.group_by(by).agg(c=(pl.len() * pl.col("act").sum() / pl.col(src).sum() + shrink * overall) / (pl.len() + shrink))
    return target[src] * target.select(by).join(t, on=by, how="left", maintain_order="left")["c"].fill_null(overall)


def summary(d: pl.DataFrame, methods: list[str]) -> pl.DataFrame:
    rows = []
    for m in methods:
        e = d[m] - d["act"]
        rows.append(dict(method=m, route_total_err=cell_error(d, m, ROUTE_CELL), segment_total_err=cell_error(d, m, SEGMENT_CELL),
                         bias_s=e.mean(), bias_pct=e.sum() / d["act"].sum(), bias_mid=e.filter(d["last"] == 0).mean(),
                         bias_last=e.filter(d["last"] == 1).mean(), RMSE=(e ** 2).mean() ** 0.5, MAE=e.abs().mean()))
    return pl.DataFrame(rows)


def train_mean(lags: list[int]) -> None:
    yt, yv = np.array(load("train_y")[:, 0]), np.array(load("val_y")[:, 0])
    for lag in lags:
        bt, bv = np.array(load(f"train_lag{lag}")[:, BASE]), np.array(load(f"val_lag{lag}")[:, BASE])
        fit(lag, len(LAGCOLS), yt - bt, yv - bv, {"MEAN": L2}, lambda q: OUT / "models_mean" / f"lag{lag}_{q}.txt")


def _dates(split: int) -> pl.DataFrame:
    """service_date and act_run_s of a sample, in the row order of matrix.py."""
    return pl.concat([pl.read_parquet(f, columns=["split", "service_date", "act_run_s"]).filter(pl.col("split") == split) for f in route_files()])


def _frame(split: int, lag: int, dates: pl.DataFrame, idx: np.ndarray) -> pl.DataFrame:
    n = {0: "train", 1: "val"}[split]
    x, z, y = load(f"{n}_static")[idx], load(f"{n}_lag{lag}")[idx], np.array(load(f"{n}_y")[idx], "f8")
    if not np.array_equal(dates["act_run_s"].to_numpy()[idx], y[:, 0]):
        raise ValueError("rows/ and matrix/ are not in the same order: run matrix again")
    col = lambda c, t: x[:, STATIC.index(c)].astype(t)
    base, mean = z[:, BASE].astype("f8"), z[:, LAGCOLS.index("r28_sdh_act")].astype("f8")
    corrected = lambda p: np.maximum(1.0, base + predict(lgb.Booster(model_file=str(OUT / p)), x, z))
    d = pl.DataFrame(dict(segment_code=col("segment_code", "i4"), dt=col("day_type_code", "i1"), hour=col("hour", "i1"), last=col("is_last", "i1"),
                          date=dates["service_date"].to_numpy()[idx], dist_m=col("dist_m", "f8"), act=y[:, 0], TT=y[:, 1], R28med=base,
                          R28mean=np.where(np.isnan(mean), base, mean), CORR=corrected(f"models/lag{lag}_CORR.txt")))
    if split == 1:
        d = d.with_columns(MEAN=pl.Series(corrected(f"models_mean/lag{lag}_MEAN.txt")))
    codes = pl.read_parquet(OUT / "segment_codes.parquet").select("segment_code", route="gtfs_route_id")
    return d.with_columns(band=hour_band(), month=pl.col("date").dt.month()).join(codes, on="segment_code", how="left", maintain_order="left")


def history(lags=(0, 90)) -> None:
    dates = {s: _dates(s) for s in (0, 1)}
    since = lambda s, day: np.flatnonzero((dates[s]["service_date"] >= day).to_numpy())
    past, scored = since(0, datetime.date(2024, 1, 1)), since(1, datetime.date(2024, 10, 1))
    tables = []
    for lag in lags:
        f, d = _frame(0, lag, dates[0], past), _frame(1, lag, dates[1], scored)
        d = d.with_columns(TTxG=scale(d, f, "TT", GROUP), R28meanxG=scale(d, f, "R28mean", GROUP), CORRxC=scale(d, f, "CORR", []),
                           CORRxG=scale(d, f, "CORR", GROUP), CORRxS=scale(d, f, "CORR", ["segment_code"], 200))
        d.write_parquet(OUT / f"co2_in_lag{lag}.parquet")
        tables.append(summary(d, ["TT", "R28med", "R28mean", "TTxG", "R28meanxG", "CORR", "CORRxC", "CORRxG", "CORRxS", "MEAN"])
                      .with_columns(age=pl.lit(lag)))
    t = pl.concat(tables)
    t.write_csv(OUT / "bias_fair.csv")
    s = t.group_by("method", maintain_order=True).agg(primary=pl.col("route_total_err").mean(), worst_bias=pl.col("bias_pct").abs().max())
    print(t), print(s), print("choice by the rule:", choose(s, HISTORY_ORDER))


def _sample(name: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    x, y, cols = load(f"{name}_static"), load(f"{name}_y"), [STATIC.index(c) for c in NOHIST]
    i = np.sort(np.random.default_rng(poc.SEED).permutation(len(y))[:n])
    return np.concatenate([x[i[a:a + 200_000]][:, cols] for a in range(0, len(i), 200_000)]), np.array(y[i], "f8")


def heldout_rows() -> pl.DataFrame:
    """The 29 held-out routes, July to December 2024. They were never used for training."""
    return (pl.scan_parquet(str(FEATURES / "month=2024-*" / "features.parquet"))
              .filter((pl.col("service_date") >= poc.VAL_START) & (pl.col("service_date") < poc.TEST_START)
                      & pl.col("gtfs_route_id").is_in(load_spec()["routes"]["heldout_routes"]))
              .with_columns(month=pl.col("service_date").dt.month(), weekday=pl.col("service_date").dt.weekday(),
                            day_type_code=pl.col("day_type").replace_strict(DAY_CODES, return_dtype=pl.Int8),
                            route_type_code=pl.col("route_type").replace_strict(fc.ROUTE_TYPES, default=3, return_dtype=pl.Int8))
              .select("gtfs_route_id", "segment_id", "service_date", "act_run_s", *NOHIST).collect())


def no_history() -> None:
    (xt, yt), (xv, yv), t = _sample("train", poc.TRAIN_ROWS), _sample("val", poc.VAL_ROWS), heldout_rows()
    x, cats = f32(t, NOHIST), [c for c in NOHIST if c in poc.CATEGORICAL]

    def model(name: str, objective: dict, base: bool) -> tuple[np.ndarray, np.ndarray]:
        """Predictions on the held-out routes and on the training sample. `base`: learn the difference from the timetable."""
        p, b = {**PARAMS, **objective}, (lambda y: y[:, 1] if base else 0)
        tr = lgb.Dataset(xt, yt[:, 0] - b(yt), feature_name=NOHIST, categorical_feature=cats, params=p)
        va = lgb.Dataset(xv, yv[:, 0] - b(yv), feature_name=NOHIST, categorical_feature=cats, reference=tr, params=p)
        m = lgb.train(p, tr, 2000, valid_sets=[va], callbacks=[lgb.early_stopping(50, verbose=False)])
        (OUT / "models_mean").mkdir(exist_ok=True)
        m.save_model(str(OUT / "models_mean" / f"{name}.txt"), num_iteration=m.best_iteration)
        return np.maximum(1.0, m.predict(x) + (t["sched_run_s"].to_numpy() if base else 0)), np.maximum(1.0, m.predict(xt) + b(yt))

    nh, nh_train = model("NH", {"objective": "quantile", "alpha": 0.5, "metric": "quantile"}, False)
    mean, _ = model("NH_MEAN", L2, False)
    mean_s, _ = model("NH_MEAN_S", L2, True)
    band = pl.sum_horizontal([(pl.col("tt_kmh") > b).cast(pl.Int8) for b in poc.TT_BANDS])
    f = pl.DataFrame({c: xt[:, NOHIST.index(c)] for c in ("is_last", "hour", "day_type_code", "tt_kmh")}).with_columns(
        act=pl.Series(yt[:, 0]), TT=pl.Series(yt[:, 1]), NH=pl.Series(nh_train), band=hour_band(), tb=band).rename({"is_last": "last", "day_type_code": "dt"})
    d = t.select(pl.col("is_last").cast(pl.Float32).alias("last"), pl.col("hour").cast(pl.Float32), pl.col("day_type_code").cast(pl.Float32).alias("dt"),
                 pl.col("tt_kmh").cast(pl.Float32), "month", "dist_m", route="gtfs_route_id", segment_code="segment_id", date="service_date",
                 act=pl.col("act_run_s").cast(pl.Float64), TT=pl.col("sched_run_s").cast(pl.Float64)).with_columns(
        NH=pl.Series(nh), NH_MEAN=pl.Series(mean), NH_MEAN_S=pl.Series(mean_s), band=hour_band(), tb=band)

    def lookup(value: pl.Expr) -> pl.Series:       # B2: ratio per last-segment flag x timetable-speed band x day type x hour
        r = d.select("last", "tb", "dt", "hour")
        levels = [["last", "tb", "dt", "hour"], ["last", "tb", "dt"], ["last", "tb"], ["last"]]
        for i, k in enumerate(levels):
            r = r.join(f.group_by(k).agg(value.alias(f"v{i}"), n=pl.len()).filter(pl.col("n") >= poc.MIN_N).drop("n"), on=k, how="left", maintain_order="left")
        return d["TT"] * r.select(pl.coalesce([f"v{i}" for i in range(len(levels))])).to_series()

    d = d.with_columns(B2=lookup((pl.col("act") / pl.col("TT")).median()), B2mean=lookup(pl.col("act").sum() / pl.col("TT").sum()),
                       TTxG=scale(d, f, "TT", GROUP), NHxG=scale(d, f, "NH", GROUP))
    d.drop("band", "tb", "tt_kmh").write_parquet(OUT / "co2_in_nohist.parquet")
    r = summary(d, ["TT", "TTxG", "B2", "B2mean", "NH", "NHxG", "NH_MEAN_S", "NH_MEAN"])
    r.write_csv(OUT / "bias_nohistory.csv")
    print(r), print("choice by the rule:", choose(r, NOHIST_ORDER, "route_total_err", "bias_pct"))


if __name__ == "__main__":
    pl.Config.set_tbl_cols(20), pl.Config.set_tbl_rows(60), pl.Config.set_tbl_width_chars(210), pl.Config.set_float_precision(4)
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "train":
        train_mean([int(a) for a in sys.argv[2:]])
    elif step == "history":
        history()
    elif step == "no-history":
        no_history()
    else:
        raise SystemExit(__doc__)
