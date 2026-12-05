import json

import numpy as np
import pandas as pd
import pytest

from src.ai2 import backtest as bt
from src.ai2 import eval_spec as es


def _panel(rows):
    base = dict(usable=True, segment=1, covid=False, vrm=1e6, size_class="51-250", fuel_mix="diesel", active_buses=60.0)
    p = pd.DataFrame([{**base, **r} for r in rows])
    p["intensity_kg_vrm"] = p["co2_t"] * 1000 / p["vrm"]
    return p


def test_eligibility_needs_history_same_segment_and_positive_target():
    rows = [dict(ntd_id="a", report_year=y, co2_t=1000.0 + y) for y in range(2015, 2021)]
    rows += [dict(ntd_id="b", report_year=y, co2_t=500.0) for y in (2018, 2019)]                  # only 2 years
    rows += [dict(ntd_id="c", report_year=y, co2_t=500.0, segment=1 if y < 2020 else 2) for y in range(2016, 2021)]
    rows += [dict(ntd_id="d", report_year=y, co2_t=500.0 if y < 2020 else 0.0) for y in range(2016, 2021)]  # fully electric
    rows += [dict(ntd_id="e", report_year=y, co2_t=500.0, usable=y != 2019) for y in range(2015, 2021)]     # origin unusable
    e = bt.eligible(_panel(rows), origin=2019, horizon=1)
    assert e["ntd_id"].tolist() == ["a"]
    assert e.loc[0, "n_hist"] == 5 and e.loc[0, "target_year"] == 2020


def test_baselines_n0_n1_n2_use_only_years_up_to_origin():
    rows = [dict(ntd_id="a", report_year=y, co2_t=100.0 * (y - 2010), vrm=1e5 * (y - 2010)) for y in range(2015, 2020)]
    rows.append(dict(ntd_id="a", report_year=2020, co2_t=99999.0, vrm=1e5))                     # target: never used
    b = bt.baselines(_panel(rows), origin=2019, horizon=1).iloc[0]
    assert b["N0"] == 900                                    # 2019 value
    assert b["N1"] == pytest.approx(1000)                    # straight line 100/yr
    assert b["N2"] == pytest.approx(10e5 * 1.0 / 1000)       # miles line (10e5) x intensity (constant 1 kg/mi)


def test_trend_floored_at_zero():
    rows = [dict(ntd_id="a", report_year=y, co2_t=c) for y, c in zip(range(2015, 2020), [900, 700, 500, 300, 100])]
    rows.append(dict(ntd_id="a", report_year=2021, co2_t=50.0))
    b = bt.baselines(_panel(rows), origin=2019, horizon=2).iloc[0]
    assert b["N1"] == 0.0


def test_capped_error_and_bootstrap():
    d = pd.DataFrame({"ntd_id": list("abcd"), "co2_t": [100.0, 100.0, 100.0, 1.0],
                      "m": [110.0, 90.0, 100.0, 100.0], "base": [120.0, 80.0, 120.0, 1.0]})
    assert bt.ape(d, "m").tolist() == [0.1, 0.1, 0.0, 1.0]                  # 9,900% capped at 100%
    s = bt.scores(d, ["m", "base"])
    assert s.loc["m", "cMAPE"] == pytest.approx(0.3) and s.loc["m", "MAPE"] == pytest.approx(24.8)
    imp, lo, hi = bt.bootstrap_ratio(d, "m", "base", n=200)
    assert imp == pytest.approx(1.2 / 0.6 - 1) and lo <= imp <= hi


def test_spec_is_frozen_and_tamper_evident(tmp_path):
    spec = es.load_spec()
    assert spec["targets"]["T1_primary"]["minimum"] == -0.05
    assert spec["windows"]["test"]["1"] == [2022, 2023, 2024]
    assert all(o + int(h) <= 2022 for h, os_ in spec["windows"]["practice"].items() for o in os_)   # practice never sees test
    assert all(o + int(h) >= 2023 for h, os_ in spec["windows"]["test"].items() for o in os_)
    bad = dict(spec); bad["targets"] = {**spec["targets"], "T1_primary": {**spec["targets"]["T1_primary"], "minimum": -0.01}}
    f = tmp_path / "spec.json"; f.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="edited"):
        es.load_spec(f)


def test_spec_refuses_a_different_panel():
    p = bt.load_panel()
    es.load_spec(panel=p)
    q = p.copy(); q.loc[q.index[0], "co2_t"] += 1.0
    with pytest.raises(ValueError, match="panel differs"):
        es.load_spec(panel=q)


def test_phase51_run_follows_spec_windows():
    from src.ai2 import baselines as b51
    rows = [dict(ntd_id=a, report_year=y, co2_t=1000.0 + 10 * y + k) for k, a in enumerate("xy") for y in range(2015, 2026)]
    p = _panel(rows)
    spec = {"windows": {"practice": {"1": [2017, 2018]}, "test": {"1": [2022, 2024]}}}
    f = b51.run(spec, p)
    assert sorted(f.loc[f.part == "test", "target_year"].unique()) == [2023, 2025]
    assert f.loc[f.part == "practice", "target_year"].max() <= 2022
    sc = b51.score_table(f)
    assert set(sc.loc[sc.part == "test", "scope"]) == {"all"}            # test targets are never COVID years
    assert sc.loc[(sc.part == "test") & (sc.method == "N1"), "cMAPE"].item() < 1e-9   # a perfect line is forecast exactly
