"""Checks for the fuel go/no-go test on made-up data (no downloads)."""
import hashlib

import numpy as np
import polars as pl

from src.ai2 import fuel_gate as g


def track(seconds, mps, gal_per_s, start=0.0, lon0=-85.3, fuel0=100.0):
    t = np.arange(seconds)
    return pl.DataFrame({"ms": ((start + t) * 1000).astype(np.int64), "local": ["2019-08-22 08:00:00:000"] * seconds,
                         "fuel": fuel0 + t * gal_per_s, "lat": np.full(seconds, 35.05), "lon": lon0 + t * mps / g.M_LON})


flat = lambda la, lo: np.zeros(len(la), np.float32)


def test_pass_mark_is_unchanged():
    assert hashlib.sha256(g.SPEC.read_bytes()).hexdigest() == g.SPEC_SHA


def test_distance_time_and_fuel_are_kept():
    c = g.crossings(g.points(track(601, 10, 0.001)), 1, flat)
    assert abs(c["m"].sum() - 6000) < 60 and abs(c["s"].sum() - 600) < 6 and abs(c["gal"].sum() - 0.6) < 0.006


def test_long_stops_are_removed_and_short_ones_kept():
    def drive(stop):
        a = track(300, 10, 0.001)
        b = track(stop, 0, 0.0005, 300, a["lon"][-1], a["fuel"][-1])
        return pl.concat([a, b, track(300, 10, 0.001, 300 + stop, b["lon"][-1], b["fuel"][-1])])
    s = lambda stop: g.crossings(g.points(drive(stop)), 1, flat)["s"].sum()
    assert s(60) > 640 and s(900) < 640


def test_gaps_are_not_counted_as_driving():
    a = track(300, 10, 0.001)
    b = track(300, 10, 0.001, 2000, a["lon"][-1] + 0.05, 105.0)
    assert g.crossings(g.points(pl.concat([a, b])), 1, flat)["gal"].sum() < 0.61


def fake(days=20, buses=(1, 2, 3), effect=0.0, seed=0):
    rng, rows = np.random.default_rng(seed), []
    for b in buses:
        for d in range(days):
            for i in range(240):
                road, pace = i % 4, 0.08 + 0.04 * (i % 7)
                m, sec = 200.0, 200 * pace * rng.lognormal(0, 0.2)
                gal = (0.00008 * m + 0.0006 * 200 * pace) * (1 + effect * (road - 1.5)) * rng.lognormal(0, 0.1)
                rows.append((i, 0, 0, f"2019-09-{d + 1:02d}", 8 + i // 30, float(i), m, sec, gal, 0.0, 0.0, b, 0.0, 0.0, 0.0, road, 0, i // 60))
    return pl.DataFrame(rows, orient="row", schema=["cx", "cy", "head", "day", "hour", "t", "m", "s", "gal", "x", "y", "bus", "climb", "descent", "net_grade", "road", "weekend", "part"])


def score(d, fold):
    r = g.summarise(d, g.cross(d, fold))
    return r.filter(pl.col("method") == "ML correction").row(0, named=True)


def test_predictions_never_use_the_scored_time_or_fuel():
    d = fake(days=8)
    tr, te = d.filter(pl.col("bus") != 3), d.filter(pl.col("bus") == 3)
    a = g.fit_predict(tr, te)
    b = g.fit_predict(tr, te.with_columns(pl.col("s") * 3, pl.col("gal") * 5))
    for k in ("Fixed fuel per km", "Speed curve", "ML correction"):
        assert np.allclose(a[k], b[k])


def test_a_real_effect_is_found_and_no_effect_is_not_invented():
    real, none = fake(effect=0.2), fake(effect=0.0)
    # stretches here mix all roads equally, so score each road on its own stretch
    real, none = (x.with_columns(pl.col("road").alias("part")) for x in (real, none))
    f = g.day_folds(real["day"].to_numpy(), 5)
    assert score(real, f)["vs_curve_pct"] < -30
    assert score(none, f)["vs_curve_pct"] > -10
