"""AI 2 Phase 5.3, step 1 (practice only): is CO2 per revenue mile more predictable than its own persistence?

    python -m src.ai2.step1_intensity

Option 1 of docs/A2_phase5_3_options.md: the planner gives next year's revenue miles, AI 2 predicts CO2 per mile, and
CO2 = planned miles x predicted CO2 per mile. In the backtest the actual target-year miles stand in for planned miles,
so the CO2 error equals the error in CO2 per mile.

Rules:
  - practice windows of the frozen spec only (targets 2018-2022); the test targets 2023-2025 are never loaded
  - scored rows: bt.eligible() rows that also have target-year revenue miles; selection and scores on non-COVID
    targets (2018, 2019, 2022 at 1 year; 2019, 2022 at 2 years)
  - same features, learners and damping k as Phase 5.2 (src/ai2/models.py), target = log change of CO2 per mile
  - baselines: I0 = CO2 per mile of the origin year; I1 = straight-line trend of CO2 per mile over the history window;
    I2 = I0 x the pooled median yearly change of CO2 per mile in earlier pairs (no learning beyond a median)
  - two estimates of the gain: best configuration on all practice targets (optimistic), and leave-one-target-year-out
    (choose the configuration on two target years, score the third), which is the honest one
  - stop rule (options note, section 5): continue only if the honest gain vs the best baseline is at least 5% and its
    bootstrap interval lies below zero

Writes data/interim/ai2_step1/: grid.csv, scores.csv, summary.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.ai2 import backtest as bt
from src.ai2 import models as m5
from src.ai2.eval_spec import load_spec
from src.ntd.io import ROOT

OUT = ROOT / "data" / "interim" / "ai2_step1"
CONFIGS = ([("ridge", a) for a in (1.0, 10.0, 100.0, 1000.0)]
           + [("lgbm", (l, n)) for l in (4, 8) for n in (100, 300)])
KS = m5.KS


def rows_for(p, T, h):
    """Eligible rows of one practice window with target miles and the I0/I1/I2 forecasts of CO2 (t)."""
    e = bt.eligible(p, T, h)
    tgt = p[p.report_year == T + h][["ntd_id", "segment", "vrm"]].rename(columns={"vrm": "vrm_target"})
    e = e.merge(tgt, on=["ntd_id", "segment"])
    e = e[(e.vrm_target > 0) & (e.intensity_kg_vrm > 0)].copy()
    hist = bt.history(p, T)
    hist = hist[hist.ntd_id.isin(e.ntd_id) & (hist.intensity_kg_vrm > 0)]
    i1 = bt._trend(hist, "intensity_kg_vrm", T + h)
    # pooled median yearly log change of CO2 per mile, from pairs whose target year is <= T
    d = []
    for o in range(m5.FIRST_TRAIN_ORIGIN, T):
        pr = m5.pairs(p, o, 1)
        d.append(pr["y_int"].dropna())
    drift = float(np.median(np.concatenate(d))) if d else 0.0
    to_t = e.vrm_target / 1000
    e["I0"] = e.intensity_kg_vrm * to_t
    e["I1"] = e.ntd_id.map(i1).clip(lower=0) * to_t
    e["I2"] = e.intensity_kg_vrm * np.exp(drift * h) * to_t
    return e


def predict_int_change(D, T, h, cfg, rows):
    learner, par = cfg
    tr = D.train(T, h)
    tr = tr[tr.y_int.notna()]
    if len(tr) < 50:
        return np.zeros(len(rows))
    te = rows[["ntd_id"]].join(D.f(T), on="ntd_id").assign(covid_target=float(T + h in m5.COVID))
    fit = m5._ridge_fit_predict if learner == "ridge" else m5._lgbm_fit_predict
    return fit(tr, tr.y_int.to_numpy(), te, par)


def main():
    p = bt.load_panel()
    spec = load_spec(panel=p)
    p = p[p.report_year <= 2022]                                   # practice only: test targets are never loaded
    D = m5.Data(p)
    m5.FEATS = list(D.f(2017).columns) + ["covid_target"]
    OUT.mkdir(parents=True, exist_ok=True)

    grid, scores, summary = [], [], {}
    for h in (1, 2):
        origins = [T for T in spec["windows"]["practice"][str(h)] if T + h <= 2022]
        base = pd.concat([rows_for(p, T, h) for T in origins], ignore_index=True)
        base = base[~base.covid].reset_index(drop=True)          # selection and scores on non-COVID targets
        years = sorted(base.target_year.unique())
        for cfg in CONFIGS:
            ch = pd.concat([pd.Series(predict_int_change(D, T, h, cfg, base[base.origin == T]),
                                      index=base.index[base.origin == T])
                            for T in sorted(base.origin.unique())])
            for k in KS:
                col = f"{cfg[0]}|{cfg[1]}|{k}"
                base[col] = base.I0 * np.exp(k * ch.reindex(base.index).to_numpy())
                for y in years + ["all"]:
                    s = base if y == "all" else base[base.target_year == y]
                    grid.append({"horizon": h, "config": col, "target_year": y, "cMAPE": bt.ape(s, col).mean()})
        g = pd.DataFrame(grid)
        g = g[g.horizon == h]
        cols = [c for c in base.columns if "|" in c]

        # best baseline and optimistic best configuration (all practice targets)
        b = {x: bt.ape(base, x).mean() for x in ("I0", "I1", "I2")}
        best_b = min(b, key=b.get)
        top = g[g.target_year == "all"].sort_values("cMAPE").iloc[0].config
        # honest: leave one target year out
        base["LOYO"] = np.nan
        loyo_pick = {}
        for y in years:
            other = g[(g.target_year != "all") & (g.target_year != y)]
            # cMAPE over the other years, weighted by their row counts
            n = base.groupby("target_year").size()
            other = other.assign(w=other.target_year.map(n))
            pick = (other.assign(x=other.cMAPE * other.w).groupby("config").x.sum()
                    / other.groupby("config").w.sum()).idxmin()
            loyo_pick[int(y)] = pick
            mask = base.target_year == y
            base.loc[mask, "LOYO"] = base.loc[mask, pick]
        sc = bt.scores(base, ["I0", "I1", "I2", top, "LOYO"]).reset_index()
        sc.insert(0, "horizon", h)
        scores.append(sc)
        res = {"rows": len(base), "target_years": [int(y) for y in years], "baselines_cMAPE": {k: round(v, 4) for k, v in b.items()},
               "best_baseline": best_b, "optimistic_config": top,
               "optimistic_cMAPE": round(bt.ape(base, top).mean(), 4),
               "optimistic_vs_best": [round(v, 4) for v in bt.bootstrap_ratio(base, top, best_b)],
               "loyo_picks": loyo_pick, "loyo_cMAPE": round(bt.ape(base, "LOYO").mean(), 4),
               "loyo_vs_best": [round(v, 4) for v in bt.bootstrap_ratio(base, "LOYO", best_b)],
               "loyo_vs_I0_by_year": {int(y): round(bt.ape(base[base.target_year == y], "LOYO").mean()
                                                    / bt.ape(base[base.target_year == y], "I0").mean() - 1, 4)
                                      for y in years}}
        pt, lo, hi = res["loyo_vs_best"]
        res["continue"] = bool(pt <= -0.05 and hi < 0)
        summary[str(h)] = res
        print(f"h={h}: {json.dumps(res, indent=1)}", flush=True)

    pd.DataFrame(grid).round(5).to_csv(OUT / "grid.csv", index=False)
    pd.concat(scores).round(5).to_csv(OUT / "scores.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
