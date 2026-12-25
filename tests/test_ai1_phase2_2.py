import datetime as dt
import hashlib
import json

import numpy as np
import polars as pl
import pytest

from src.ai1 import feature_check as fc
from src.ai1 import metrics, poc
from src.ai1.eval_spec import load_spec
from src.ai1.phase2_2 import average_time, co2, common, freeze, prep, report, score, train

D0 = dt.date(2024, 1, 1)
SHARE = {"train": 0.5, "validation": 0.5, "seed": 7}


def _trips(days=500, segments=("9|0|a|b", "9|0|b|c"), start=D0, seed=0, per_day=3):
    """One route, two segments, two hours, `per_day` trips per hour, some days without service."""
    rng, rows = np.random.default_rng(seed), []
    for i in range(days):
        if rng.random() < 0.1:
            continue
        day = start + dt.timedelta(days=i)
        kind = {5: "Saturday", 6: "Sunday"}.get(day.weekday(), "Weekday")
        rows += [(s, day, kind, h, 200 + 20 * j, int(rng.integers(100, 500))) for j, s in enumerate(segments) for h in (8, 17) for _ in range(per_day)]
    d = pl.DataFrame(rows, schema=["segment_id", "service_date", "day_type", "hour", "sched_run_s", "act_run_s"], orient="row")
    fill = {c: pl.lit(1.0, pl.Float32) for c in prep.RAW if c not in d.columns}
    fill |= {"gtfs_route_id": pl.lit("9"), "route_type": pl.lit("local"), "is_last": pl.col("segment_id") == segments[-1],
             "dist_m": pl.lit(1000.0), "silver_line": pl.lit(False), "snowing": pl.lit(False), "snow_24h": pl.lit(False), "precip_mm": pl.lit(0.0)}
    return d.with_columns(pl.col("hour").cast(pl.Int8), **fill).select(prep.RAW)


def _q(d):
    return d.sort(*common.KEY, "service_date", maintain_order=True).select(*common.KEY, "service_date", "sched_run_s")


# ---------------------------------------------------------------- rules and settings
def test_the_plan_is_the_one_frozen_before_the_2025_test():
    h = hashlib.sha256((common.PLANS / "plan.json").read_bytes()).hexdigest()
    assert h == "ab984795b8caaf2f7314a4db4d033581f62ca71bda63cfe9f1b3369dd1e90bb2"      # plan_sha256 in selection.json


def test_heldout_and_new_routes_are_excluded():
    r = load_spec()["routes"]
    assert set(common.excluded_routes()) == set(r["heldout_routes"]) | {"712", "713"}


def test_prep_refuses_a_heldout_route(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, "OUT", tmp_path)
    pl.DataFrame({"segment_id": ["1|x"], "gtfs_route_id": ["1"], "segment_code": [0]}).write_parquet(tmp_path / "segment_codes.parquet")
    f = tmp_path / "features" / "month=2024-01"
    f.mkdir(parents=True)
    _trips(3).write_parquet(f / "features.parquet")
    monkeypatch.setattr(prep, "FEATURES", tmp_path / "features")
    with pytest.raises(SystemExit, match="held-out"):
        prep.main([load_spec()["routes"]["heldout_routes"][0]])


def test_no_model_input_is_weather_or_the_answer():
    used = set(common.STATIC + common.LAGCOLS)
    assert not used & set(fc.WEATHER) and "act_run_s" not in used
    assert common.LAGCOLS[:common.N_RECENT] == fc.RECENT and common.LAGCOLS[common.BASE] == "base"


# ---------------------------------------------------------------- time windows
@pytest.mark.parametrize("lag", [0, 7, 90])
def test_rolling_medians_match_a_direct_calculation(lag):
    d = _trips()
    q = _q(d)
    t = prep.lag_table(d, q, lag)
    full = pl.concat([q, t], how="horizontal")
    for i in np.random.default_rng(1).choice(full.height, 40, replace=False):
        r = full.row(int(i), named=True)
        end = r["service_date"] - dt.timedelta(days=lag)
        same = d.filter((pl.col("segment_id") == r["segment_id"]) & (pl.col("day_type") == r["day_type"]) & (pl.col("hour") == r["hour"]))
        for days, col in ((28, "R28_median"), (365, "R365_median")):
            v = same.filter((pl.col("service_date") >= end - dt.timedelta(days=days)) & (pl.col("service_date") < end))["act_run_s"]
            if col == "R365_median" and r["service_date"] < poc.TEST_START:
                assert r[col] is None                                       # only calculated for the test year
            elif v.len() == 0:
                assert r[col] is None
            else:
                assert r[col] == pytest.approx(v.median())
                if days == 28:
                    assert r["R28_n"] == v.len() and r["r28_sdh_act"] == pytest.approx(v.mean(), rel=1e-6)


@pytest.mark.parametrize("lag", [0, 30])
def test_inputs_never_use_the_same_day_or_newer_data(lag):
    d = _trips(200)
    day = D0 + dt.timedelta(days=150)
    changed = d.with_columns(act_run_s=pl.when(pl.col("service_date") >= day - dt.timedelta(days=lag)).then(9999).otherwise(pl.col("act_run_s")))
    q = _q(d)
    a, b = (pl.concat([q, prep.lag_table(x, q, lag)], how="horizontal").filter(pl.col("service_date") <= day) for x in (d, changed))
    assert a.equals(b)
    later = pl.concat([q, prep.lag_table(changed, q, lag)], how="horizontal").filter(pl.col("service_date") > day + dt.timedelta(days=8))
    assert (later["R28_median"] > 1000).any()                               # the change does show up afterwards


def test_b1_uses_training_days_only_and_falls_back_below_20_trips():
    d = _trips(330, per_day=1)
    codes = pl.DataFrame({"segment_id": ["9|0|a|b", "9|0|b|c"], "segment_code": [0, 1]})
    a, keep = prep.route_rows(d, codes, SHARE)
    b, _ = prep.route_rows(d.with_columns(act_run_s=pl.when(pl.col("service_date") >= poc.VAL_START).then(9999).otherwise(pl.col("act_run_s"))), codes, SHARE)
    assert a["B1_time"].equals(b["B1_time"]) and a["B1_ratio"].equals(b["B1_ratio"])
    rare = d.filter(~((pl.col("day_type") == "Sunday") & (pl.col("service_date") > D0 + dt.timedelta(days=60))))     # < 20 Sundays per key
    x, _ = prep.route_rows(rare, codes, SHARE)
    got = x.filter((pl.col("day_type") == "Sunday") & (pl.col("segment_code") == 0))["B1_time"].unique()
    train = rare.filter((pl.col("segment_id") == "9|0|a|b") & (pl.col("service_date") < poc.VAL_START))
    assert train.filter(pl.col("day_type") == "Sunday").height < poc.MIN_N
    assert got.to_list() == [train["act_run_s"].median()]
    assert keep.filter(a["split"] == 2).all()                               # every test row is kept
    assert keep.filter(a["split"] == 0).mean() == pytest.approx(0.5, abs=0.1)


def test_missing_rolling_median_falls_back_to_b1_and_is_flagged():
    d = pl.DataFrame({"B1_time": [100.0, 120.0], "sched_run_s": [50, 60], "R28_median": [None, 90.0], "R28_n": [None, 4.0]})
    x = common.base_columns(d)
    assert x["base"].to_list() == [100.0, 90.0] and x["base_fallback"].to_list() == [True, False]
    assert x["R28_n"].to_list() == [0.0, 4.0] and x["base_vs_sched"].to_list() == [2.0, 1.5]


# ---------------------------------------------------------------- choice, freeze, scoring
def test_the_choice_takes_the_lowest_validation_error():
    act = np.array([10.0, 20, 30, 40])
    r = train.pick(act, act + 4, act - 4, act + 1)
    assert r["blend_w"] == 0.5 and r["validation_mae"] == {"R28med": 4.0, "AI1": 4.0, "CORR": 1.0, "BLEND": 0.0} and r["chosen"] == "BLEND"


def test_freeze_runs_once_and_detects_a_changed_model(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "lag0_CORR.txt").write_text("model")
    x = dict(chosen="CORR", blend_w=0.6, validation_mae={"CORR": 1.0}, B1_time=2.0, B0=3.0, validation_coverage_p10_p90=0.8)
    (tmp_path / "val_lag0.json").write_text(json.dumps(x))
    freeze.freeze(tmp_path, [0])
    assert freeze.load_selection(tmp_path)["ages"]["0"]["chosen"] == "CORR"
    with pytest.raises(SystemExit, match="already frozen"):
        freeze.freeze(tmp_path, [0])
    (tmp_path / "models" / "lag0_CORR.txt").write_text("another model")
    with pytest.raises(ValueError, match="lag0_CORR"):
        freeze.load_selection(tmp_path)


def _scored(n=4000):
    rng = np.random.default_rng(3)
    act = rng.integers(60, 600, n).astype(float)
    return pl.DataFrame(dict(service_date=[D0 + dt.timedelta(days=int(i)) for i in rng.integers(0, 40, n)], act_run_s=act, dist_m=rng.uniform(200, 3000, n),
                             A=act * rng.uniform(0.8, 1.3, n), B=act * rng.uniform(0.6, 1.6, n), fb=np.zeros(n)))


def test_error_sums_give_the_frozen_metrics():
    d = _scored()
    s = d.group_by("service_date").agg(score.sums(["A", "B"]))
    a, n = d["act_run_s"], s["n"].sum()
    assert report.mae(s, "A") == pytest.approx(metrics.mae(d["A"], a))
    assert (s["sq_A"].sum() / n) ** 0.5 == pytest.approx(metrics.rmse(d["A"], a))
    assert s["ape_A"].sum() / n == pytest.approx(metrics.mape(d["A"], a))
    assert s["spd_A"].sum() / s["dist"].sum() == pytest.approx(metrics.speed_mae_kmh_weighted(d["A"], a, d["dist_m"]))
    point, lo, hi = report.improvement(s, "A", "B")
    assert point == pytest.approx(metrics.improvement(metrics.mae(d["A"], a), metrics.mae(d["B"], a)))
    assert lo < point < hi < 0


def test_reporting_groups_cover_every_hour_and_the_spec_groups():
    d = pl.DataFrame({"hour": range(24)}).with_columns(pl.col("hour").cast(pl.Int8))
    spec = load_spec()["groups"]
    assert set(d.select(score.groups()["hour_band"]).to_series()) == set(spec["hour_band"])
    w = pl.DataFrame({"snowing": [True, False, False, None], "snow_24h": [False] * 4, "precip_mm": [3.0, 2.5, 0.1, 0.0]})
    assert w.select(score.groups()["weather"]).to_series().to_list() == ["snow", "heavy rain", "light rain", "dry"]


def test_a_target_needs_both_the_limit_and_a_real_improvement():
    assert report.met((-0.13, -0.14, -0.12), -0.10)
    assert not report.met((-0.09, -0.10, -0.08), -0.10)
    assert not report.met((-0.13, -0.30, 0.01), -0.10)


# ---------------------------------------------------------------- average time
def test_errors_cancel_inside_a_cell_but_not_between_cells():
    d = pl.DataFrame({"cell": [1, 1, 2, 2], "act": [100.0] * 4, "same": [90.0, 110, 100, 100], "across": [90.0, 90, 110, 110]})
    assert common.cell_error(d, "same", ["cell"]) == 0
    assert common.cell_error(d, "across", ["cell"]) == pytest.approx(0.1)


def test_scaling_constants_come_from_the_fitting_rows_only():
    f = pl.DataFrame({"k": [1, 1, 2], "act": [120.0, 120, 50], "P": [100.0, 100, 100]})
    d = pl.DataFrame({"k": [1, 2, 3], "act": [1.0, 1, 1], "P": [100.0, 100, 100]})
    overall = 290 / 300
    assert average_time.scale(d, f, "P", ["k"]).to_list() == pytest.approx([120, 50, 100 * overall])        # unseen key: overall ratio
    assert average_time.scale(d, f, "P", []).to_list() == pytest.approx([100 * overall] * 3)
    assert average_time.scale(d, f, "P", ["k"], shrink=1e9).to_list() == pytest.approx([100 * overall] * 3)


def test_the_rule_prefers_the_simpler_method_when_nearly_tied():
    t = pl.DataFrame({"method": ["simple", "best", "biased"], "primary": [0.0505, 0.05, 0.01], "worst_bias": [0.01, 0.0, 0.05]})
    assert common.choose(t, ["simple", "best", "biased"]) == "simple"
    assert common.choose(t.with_columns(primary=pl.Series([0.06, 0.05, 0.01])), ["simple", "best", "biased"]) == "best"
    assert common.choose(t.with_columns(worst_bias=pl.lit(0.5)), ["simple", "best", "biased"]) == "none qualifies"


# ---------------------------------------------------------------- emissions
FACTORS = pl.DataFrame({"upper": [4.0, 12.1, 20.1, 120.7], **{p: [4000.0, 2000.0, 1000.0, 500.0] for p in co2.POLLUTANTS}})


def test_speed_bands_include_their_upper_limit_and_speeds_are_limited():
    kmh = np.array([0.5, 4.0, 4.001, 12.1, 12.2, 300.0])                    # 0.5 -> 2 km/h, 300 -> 80 km/h
    g = co2.emissions(np.full(6, 1000.0), 3600 / kmh, FACTORS, "CO2")
    assert g.tolist() == [4000, 4000, 2000, 2000, 1000, 500]


def test_fleet_counts_hybrids_as_diesel_and_drops_undated_buses():
    inv = pl.DataFrame({"fuel_type": ["Hybrid Diesel", "Diesel Fuel", "Compressed Natural Gas", "Diesel Fuel", "Electric Battery"],
                        "manufacture_year": [2023.0, 2020.0, 2016.0, None, 2019.0], "active_fleet": [30.0, 10.0, 60.0, 500.0, 5.0]})
    f = co2.fleet_shares(inv)
    assert f.select("fuel", "model_year", "share").rows() == [("CNG", 2016, 0.6), ("D", 2020, 0.4)]


def test_perfect_times_give_no_emission_error_and_the_better_method_wins():
    rng = np.random.default_rng(5)
    n = 6000
    act = rng.uniform(100, 700, n)
    d = pl.DataFrame(dict(route=[f"r{i}" for i in rng.integers(0, 12, n)], dt=np.zeros(n, "i1"), hour=rng.integers(6, 20, n), month=np.full(n, 10),
                          segment_code=rng.integers(0, 40, n), last=rng.integers(0, 2, n), dist_m=np.full(n, 1500.0), act=act,
                          perfect=act, good=act * 1.02, bad=act * 1.5))
    rows, tests = co2.compare("t", d, ["perfect", "good", "bad"], [("good", "bad"), ("bad", "good")], FACTORS)
    r = pl.DataFrame(rows).filter(pl.col("pollutant") == "CO2")
    p = r.filter(pl.col("method") == "perfect").row(0, named=True)
    assert p["network"] == p["total"] == p["where"] == 0
    assert r.filter(pl.col("method") == "bad")["network"].item() > 0.1       # slower buses emit more
    assert tests[0]["total_better"] and tests[0]["where_better"] and not tests[1]["total_better"]
