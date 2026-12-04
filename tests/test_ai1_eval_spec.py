import json
from datetime import date

import polars as pl
import pytest

from src.ai1 import eval_spec, metrics


def _routes():
    rows = [(f"r{i}", t, 5000 + i * 100, 5000 + i * 100) for i, t in
            enumerate(["local"] * 30 + ["frequent"] * 9 + ["commuter"] * 6)]
    rows += [("1", "frequent", 9000, 9000), ("new", "local", 0, 4000), ("gone", "local", 4000, 0), ("tiny", "local", 50, 50)]
    return pl.DataFrame(rows, schema=["gtfs_route_id", "route_type", "n_train", "n_test"], orient="row")


def test_heldout_selection_is_stratified_reproducible_and_skips_sample_and_ineligible_routes():
    a, b = eval_spec.select_heldout(_routes()), eval_spec.select_heldout(_routes())
    assert a["heldout_routes"] == b["heldout_routes"]                         # same seed -> same routes
    held = set(a["heldout_routes"])
    assert not held & {"1", "new", "gone", "tiny"}                             # PoC sample and ineligible never held out
    types = dict(zip(_routes()["gtfs_route_id"], _routes()["route_type"]))
    assert {types[h] for h in held} == {"local", "frequent", "commuter"}        # every route type represented
    assert 0.15 <= len(held) / 45 <= 0.30
    assert a["new_routes_2025_only"] == ["new"] and a["train_only_routes"] == ["gone"]


def test_spec_fingerprint_detects_edits(tmp_path):
    spec = eval_spec.build_spec(_routes())
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec))
    assert eval_spec.load_spec(p)["targets"]["T1_primary"]["vs"] == "B1_time"
    spec["targets"]["T1_primary"]["minimum"] = -0.01                            # quietly lowering the bar ...
    p.write_text(json.dumps(spec))
    with pytest.raises(ValueError):                                              # ... is detected
        eval_spec.load_spec(p)


def test_metric_definitions():
    pred, act, dist = [110, 90], [100, 100], [1000, 1000]
    assert metrics.mae(pred, act) == 10 and metrics.mape(pred, act) == 0.1
    assert metrics.rmse([100, 130], [100, 100]) == pytest.approx((450) ** 0.5)
    # speeds: actual 36 km/h; predicted 32.727 and 40 -> weighted mean |error| = (3.2727 + 4) / 2
    assert metrics.speed_mae_kmh_weighted(pred, act, dist) == pytest.approx((36 - 3600 / 110 + 40 - 36) / 2)
    assert metrics.coverage([1, 5, 9], [0, 6, 0], [2, 7, 10]) == pytest.approx(2 / 3)
    assert metrics.improvement(90, 100) == pytest.approx(-0.1)


def test_bootstrap_counts_only_real_improvements():
    days = [date(2025, 1, d) for d in range(1, 29)]
    good = pl.DataFrame({"service_date": days * 10, "act_run_s": [100.0] * 280,
                         "M": [105.0] * 280, "B": [120.0] * 280})
    pt, lo, hi = metrics.bootstrap_improvement(good, "M", "B")
    assert pt == pytest.approx(5 / 20 - 1) and hi < 0                          # clearly better on every day
    same = good.with_columns(M=pl.col("B"))
    pt, lo, hi = metrics.bootstrap_improvement(same, "M", "B")
    assert pt == 0 and not hi < 0                                               # no improvement -> does not count
