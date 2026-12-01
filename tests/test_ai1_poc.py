import polars as pl

from src.ai1 import poc


def test_lookup_falls_back_to_coarser_key_and_respects_min_n():
    train = pl.DataFrame({"seg": ["a"] * 25 + ["a"] * 5 + ["b"] * 3,
                          "hour": [8] * 25 + [9] * 5 + [8] * 3,
                          "t": [100.0] * 25 + [200.0] * 5 + [50.0] * 3})
    target = pl.DataFrame({"seg": ["a", "a", "b", "c"], "hour": [8, 9, 8, 8]})
    v, lvl = poc.lookup(train, target, [["seg", "hour"], ["seg"]], pl.col("t"), min_n=20)
    # a@8: 25 trips -> fine level; a@9: only 5 -> falls back to all of 'a' (30 trips, median 100); b: 3 trips -> none
    assert v.to_list() == [100.0, 100.0, None, None]
    assert lvl.to_list() == [0, 1, None, None]


def test_scores_mae_bias_and_improvement_vs_b0():
    d = pl.DataFrame({"act_run_s": [100.0, 200.0], "dist_m": [500.0, 500.0],
                      "B0": [150.0, 150.0], "M": [110.0, 190.0]})
    s = {r["method"]: r for r in poc.scores(d, ["B0", "M"]).iter_rows(named=True)}
    assert s["B0"]["mae_s"] == 50 and s["B0"]["bias_s"] == 0
    assert s["M"]["mae_s"] == 10 and abs(s["M"]["vs_B0"] + 0.8) < 1e-12


def test_coverage_counts_values_inside_the_range():
    d = pl.DataFrame({"act_run_s": [10.0, 20.0, 30.0, 40.0],
                      "X_p10": [5.0, 25.0, 25.0, 0.0], "X_p90": [15.0, 35.0, 35.0, 39.0]})
    assert poc.coverage(d, "X")["coverage_p10_p90"][0] == 0.5
