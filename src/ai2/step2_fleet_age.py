"""AI 2 Phase 5.3, step 2 (practice only): do fleet-age features help predict CO2 per mile?

    python -m src.ai2.step2_fleet_age

Step 1 (src/ai2/step1_intensity.py) showed that, with planned miles given, a model predicts CO2 per mile 5.4% better
than the best simple method at 2 years, but only with ridge alpha = 1000, at the edge of its grid. Step 2:
  1. adds fleet-age features from the NTD Revenue Vehicle Inventory: the share of active buses at or near the end of
     their minimum useful life (approximating FTA Circular 5010.1E by vehicle type and length), which signals that
     replacements, and so cleaner buses, are likely soon;
  2. widens the ridge grid (alpha 100 to 10,000), fixed here before any scoring;
  3. compares the step 1 features with step 1 + fleet-age features, with the same honest leave-one-target-year-out
     estimate, on the practice windows only (test targets 2023-2025 are never loaded).
The configuration with the lowest pooled practice cMAPE at each horizon is the candidate frozen in spec v2.0
(src/ai2/eval_spec_v2.py).

Writes data/interim/ai2_step2/: grid.csv, scores.csv, summary.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.ai2 import backtest as bt
from src.ai2 import models as m5
from src.ai2.eval_spec import load_spec
from src.ai2.step1_intensity import predict_int_change, rows_for
from src.ntd.io import ROOT
from src.ntd.panel import BUS

OUT = ROOT / "data" / "interim" / "ai2_step2"
INVENTORY = ROOT / "data" / "interim" / "ntd" / "vehicle_inventory.parquet"
LAST_PRACTICE_YEAR = 2022
CONFIGS = ([("ridge", a) for a in (100.0, 300.0, 1000.0, 3000.0, 10000.0)]
           + [("lgbm", (l, n)) for l in (4, 8) for n in (100, 300)])
AGE_FEATS = ["share_due", "share_due_1", "share_due_2", "life_left"]


def useful_life(vtype: pd.Series, length: pd.Series) -> pd.Series:
    """Minimum useful life in years, approximating FTA Circular 5010.1E: large heavy-duty buses 12, small heavy-duty
    (30-34 ft) 10, medium-duty (< 30 ft) 7, light-duty cutaways 5, vans and cars 4."""
    big = vtype.isin(["Articulated Bus", "Over-the-road Bus", "Double Decker Bus"])
    bus = vtype.eq("Bus")
    out = np.select(
        [big, bus & (length >= 35), bus & length.between(30, 34.99), bus & (length < 30), bus,
         vtype.eq("Cutaway"), vtype.isin(["Van", "Minivan", "Automobile", "Sports Utility Vehicle"]),
         vtype.eq("School Bus")],
        [12, 12, 10, 7, 12, 5, 4, 10], 7)
    return pd.Series(out, index=vtype.index, dtype=float)


def fleet_age_table(last_year: int = LAST_PRACTICE_YEAR) -> pd.DataFrame:
    """One row per agency-year: active-fleet-weighted shares of buses at or near the end of their useful life."""
    r = pd.read_parquet(INVENTORY)
    r = r[r["mode"].isin(BUS) & (r.report_year <= last_year)].drop_duplicates(["report_year", "ntd_id", "rvi_id"])
    r = r.copy()
    w = r["active_fleet"].fillna(0)
    myr = r["manufacture_year"].where(r["manufacture_year"].between(1950, r["report_year"] + 1))
    age = r["report_year"] - myr
    life = useful_life(r["vehicle_type"].fillna(""), r["vehicle_length_ft"].where(r["vehicle_length_ft"].between(15, 70)))
    ok = age.notna() & (w > 0)
    d = pd.DataFrame({"ntd_id": r.ntd_id, "report_year": r.report_year, "w": w.where(ok, 0),
                      "due": w.where(ok, 0) * (age >= life), "due1": w.where(ok, 0) * (age >= life - 1),
                      "due2": w.where(ok, 0) * (age >= life - 2),
                      "left": w.where(ok, 0) * (life - age).clip(-5, 15).fillna(0)})
    a = d.groupby(["ntd_id", "report_year"]).sum()
    n = a["w"].replace(0, np.nan)
    return pd.DataFrame({"share_due": a.due / n, "share_due_1": a.due1 / n, "share_due_2": a.due2 / n,
                         "life_left": a.left / n}).reset_index()


class Data(m5.Data):
    """Phase 5.2 features at each origin, plus the fleet-age features of the origin year."""
    def __init__(self, p, age):
        super().__init__(p)
        self.age = age

    def f(self, origin):
        if origin not in self._f:
            f = m5.features(self.p, origin)
            a = self.age[self.age.report_year == origin].set_index("ntd_id")[AGE_FEATS]
            self._f[origin] = f.join(a, how="left")
        return self._f[origin]


def main():
    p = bt.load_panel()
    spec = load_spec(panel=p)
    p = p[p.report_year <= LAST_PRACTICE_YEAR]                    # practice only
    age = fleet_age_table()
    D = Data(p, age)
    base_feats = list(m5.features(p, 2017).columns) + ["covid_target"]
    feature_sets = {"step1": base_feats, "step1+age": base_feats + AGE_FEATS}
    OUT.mkdir(parents=True, exist_ok=True)

    grid, scores, summary = [], [], {}
    for h in (1, 2):
        origins = [T for T in spec["windows"]["practice"][str(h)] if T + h <= LAST_PRACTICE_YEAR]
        base = pd.concat([rows_for(p, T, h) for T in origins], ignore_index=True)
        base = base[~base.covid].reset_index(drop=True)
        years = sorted(base.target_year.unique())
        n_year = base.groupby("target_year").size()
        cols = []
        for fs, feats in feature_sets.items():
            m5.FEATS = feats
            for cfg in CONFIGS:
                ch = pd.concat([pd.Series(predict_int_change(D, T, h, cfg, base[base.origin == T]),
                                          index=base.index[base.origin == T]) for T in sorted(base.origin.unique())])
                for k in m5.KS:
                    col = f"{fs}|{cfg[0]}|{cfg[1]}|{k}"
                    cols.append(col)
                    base[col] = base.I0 * np.exp(k * ch.reindex(base.index).to_numpy())
                    for y in years + ["all"]:
                        s = base if y == "all" else base[base.target_year == y]
                        grid.append({"horizon": h, "config": col, "features": fs, "target_year": y,
                                     "cMAPE": bt.ape(s, col).mean()})
        g = pd.DataFrame([x for x in grid if x["horizon"] == h])
        b = {x: bt.ape(base, x).mean() for x in ("I0", "I1", "I2")}
        best_b = min(b, key=b.get)

        def loyo(subset):
            """Leave one target year out within a subset of configurations; returns the forecast column and picks."""
            out = pd.Series(np.nan, index=base.index)
            picks = {}
            for y in years:
                o = g[g.config.isin(subset) & (g.target_year != "all") & (g.target_year != y)]
                o = o.assign(w=o.target_year.map(n_year))
                pick = (o.cMAPE * o.w).groupby(o.config).sum().div(o.w.groupby(o.config).sum()).idxmin()
                picks[int(y)] = pick
                out[base.target_year == y] = base.loc[base.target_year == y, pick]
            return out, picks

        res = {"rows": len(base), "target_years": [int(y) for y in years],
               "baselines_cMAPE": {k: round(v, 4) for k, v in b.items()}, "best_baseline": best_b, "feature_sets": {}}
        for fs in list(feature_sets) + ["either"]:
            subset = [c for c in cols if fs == "either" or c.startswith(fs + "|")]
            base[f"LOYO_{fs}"], picks = loyo(subset)
            top = g[g.config.isin(subset) & (g.target_year == "all")].sort_values("cMAPE").iloc[0]
            res["feature_sets"][fs] = {
                "pooled_best_config": top.config, "pooled_best_cMAPE": round(top.cMAPE, 4),
                "loyo_picks": picks, "loyo_cMAPE": round(bt.ape(base, f"LOYO_{fs}").mean(), 4),
                "loyo_vs_best": [round(v, 4) for v in bt.bootstrap_ratio(base, f"LOYO_{fs}", best_b)],
                "loyo_vs_I0_by_year": {int(y): round(bt.ape(base[base.target_year == y], f"LOYO_{fs}").mean()
                                                     / bt.ape(base[base.target_year == y], "I0").mean() - 1, 4)
                                       for y in years}}
        # robustness: how many settings beat the best baseline by >= 5% on the pooled practice rows
        allg = g[g.target_year == "all"].copy()
        allg["vs_best"] = allg.cMAPE / b[best_b] - 1
        res["settings_at_least_5pct"] = {fs: int(((allg.features == fs) & (allg.vs_best <= -0.05)).sum())
                                         for fs in feature_sets}
        res["settings_total_per_set"] = len(CONFIGS) * len(m5.KS)
        sc = bt.scores(base, ["I0", "I1", "I2"] + [f"LOYO_{fs}" for fs in list(feature_sets) + ["either"]]).reset_index()
        sc.insert(0, "horizon", h)
        scores.append(sc)
        summary[str(h)] = res
        print(f"h={h}: {json.dumps(res, indent=1)}", flush=True)

    pd.DataFrame(grid).round(5).to_csv(OUT / "grid.csv", index=False)
    pd.concat(scores).round(5).to_csv(OUT / "scores.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    # coverage of the new features in the scored origin rows
    cov = {int(T): float(D.f(T)[AGE_FEATS[0]].notna().mean()) for T in range(2017, 2021)}
    print("share of origin rows with fleet-age features:", cov)


if __name__ == "__main__":
    main()
