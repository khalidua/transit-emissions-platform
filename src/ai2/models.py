"""AI 2 Phase 5.2: can a learned model beat "same as last year" (N0)?

    python -m src.ai2.models

Every model forecasts a CHANGE from the origin year: forecast = CO2(T) x exp(k x predicted log change), so k = 0 is
exactly N0. Two designs (SRS M-10 / M-11):
    direct   one model of log(CO2(T+h) / CO2(T))
    decomp   two models, log change of revenue miles + log change of CO2 per mile (CO2 = miles x intensity)
Two learners: ridge regression and LightGBM (absolute-error objective). k in {0.25, 0.5, 0.75, 1} damps the change.

Rules (frozen spec src/ai2/eval_spec.json):
  - a forecast at origin T uses only panel rows with report_year <= T; the model is refitted at every origin on all
    pairs (o, o + h) with o + h <= T
  - scored rows are exactly bt.eligible() (same rows as the baselines)
  - the configuration is chosen per horizon on the practice windows, non-COVID targets only (spec: COVID targets do
    not count for selection); the test windows (targets 2023-2025) are scored once afterwards
  - 80% range: quantiles of earlier out-of-sample log errors (targets <= T, non-COVID), shown only if practice coverage
    is 75-85%

Writes data/interim/ai2_phase5_2/: practice_grid.csv, forecasts.parquet, scores.csv, by_group.csv, by_year.csv,
mbta.csv, summary.json
"""
from __future__ import annotations

import itertools
import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.ai2 import backtest as bt
from src.ai2.eval_spec import load_spec
from src.ntd.io import ROOT

warnings.filterwarnings("ignore")
OUT = ROOT / "data" / "interim" / "ai2_phase5_2"
COVID = {2020, 2021}
FIRST_TRAIN_ORIGIN = 2015
KS = (0.25, 0.5, 0.75, 1.0)
GRID = ([("ridge", d, a) for d in ("direct", "decomp") for a in (1.0, 10.0, 100.0, 1000.0)]
        + [("lgbm", d, (l, n)) for d in ("direct", "decomp") for l in (4, 8) for n in (100, 300)])


# ---------------------------------------------------------------- inputs known at the origin
def _lr(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(a / b)
    return r.replace([np.inf, -np.inf], np.nan)


def features(p: pd.DataFrame, origin: int) -> pd.DataFrame:
    """One row per agency usable at `origin`. Only rows of years origin-4 .. origin in the same series segment."""
    h = bt.history(p, origin)
    o = h[h.report_year == origin].set_index("ntd_id")
    pr = h[h.report_year == origin - 1].set_index("ntd_id").reindex(o.index)
    p2 = h[h.report_year == origin - 2].set_index("ntd_id").reindex(o.index)
    g = h.groupby("ntd_id")
    f = pd.DataFrame(index=o.index)
    for c, n in [("co2_t", "co2"), ("vrm", "vrm"), ("intensity_kg_vrm", "int"), ("upt", "upt"), ("vrh", "vrh"),
                 ("active_buses", "bus")]:
        f[f"g1_{n}"] = _lr(o[c], pr[c])
    f["g2_co2"] = _lr(o["co2_t"], p2["co2_t"])
    f["co2_vs_mean"] = _lr(o["co2_t"], g["co2_t"].mean().reindex(o.index))
    f["vrm_vs_peak"] = _lr(o["vrm"], g["vrm"].max().reindex(o.index))
    f["co2_vs_peak"] = _lr(o["co2_t"], g["co2_t"].max().reindex(o.index))
    for c in ("share_bev", "share_hybrid", "share_cng", "share_diesel", "share_gasoline", "share_new", "avg_age",
              "light_fuel_share"):
        f[c] = o[c]
    for c in ("share_bev", "share_hybrid", "share_cng", "avg_age"):
        f[f"d_{c}"] = o[c] - pr[c]
    f["log_buses"] = np.log(o["active_buses"].clip(lower=1))
    f["log_int"] = _lr(o["intensity_kg_vrm"], 1.0)
    f["spare_ratio"] = o["active_buses"] / o["voms"].clip(lower=1)
    f["n_hist"] = g.size().reindex(o.index)
    f["covid_origin"] = float(origin in COVID)
    return f


def pairs(p: pd.DataFrame, origin: int, horizon: int) -> pd.DataFrame:
    """Training pairs: origin and target usable, same segment, CO2 > 0 at both (a log change needs both)."""
    keep = ["ntd_id", "segment", "co2_t", "vrm", "intensity_kg_vrm"]
    a = p[(p.report_year == origin) & p.usable & (p.co2_t > 0)][keep]
    b = p[(p.report_year == origin + horizon) & p.usable & (p.co2_t > 0)][keep]
    e = a.merge(b, on=["ntd_id", "segment"], suffixes=("_o", "_t"))
    e["y_direct"] = np.log(e.co2_t_t / e.co2_t_o)
    e["y_vrm"] = _lr(e.vrm_t, e.vrm_o)
    e["y_int"] = _lr(e.intensity_kg_vrm_t, e.intensity_kg_vrm_o)
    e["origin"], e["covid_target"] = origin, float(origin + horizon in COVID)
    return e


class Data:
    """Caches features per origin and training pairs per (origin, horizon)."""
    def __init__(self, p):
        self.p, self._f, self._pairs = p, {}, {}

    def f(self, origin):
        if origin not in self._f:
            self._f[origin] = features(self.p, origin)
        return self._f[origin]

    def train(self, T, h):
        """All pairs (o, o + h) with o + h <= T, with origin features."""
        key = (T, h)
        if key not in self._pairs:
            parts = []
            for o in range(FIRST_TRAIN_ORIGIN, T - h + 1):
                e = pairs(self.p, o, h)
                if len(e):
                    parts.append(e.join(self.f(o), on="ntd_id", how="inner"))
            self._pairs[key] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        return self._pairs[key]


# ---------------------------------------------------------------- learners
FEATS = None   # set from the first feature table (+ covid_target)


def _ridge_fit_predict(tr, y, te, alpha):
    X, Z = tr[FEATS].astype(float), te[FEATS].astype(float)
    miss = [c for c in FEATS if X[c].isna().any() or Z[c].isna().any()]
    X = pd.concat([X.fillna(0), X[miss].isna().astype(float).add_suffix("_na")], axis=1)
    Z = pd.concat([Z.fillna(0), Z[miss].isna().astype(float).add_suffix("_na")], axis=1)
    mu, sd = X.mean(), X.std().replace(0, 1).fillna(1)
    Xs, Zs = ((X - mu) / sd).to_numpy(), ((Z - mu) / sd).to_numpy()
    yc = np.clip(y, -1, 1); y0 = yc.mean()                          # ridge with an unpenalised intercept
    beta = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(Xs.shape[1]), Xs.T @ (yc - y0))
    return Zs @ beta + y0


def _lgbm_fit_predict(tr, y, te, params):
    leaves, n = params
    params = dict(objective="l1", num_leaves=leaves, learning_rate=0.05, min_data_in_leaf=20, bagging_fraction=0.8,
                  bagging_freq=1, feature_fraction=0.8, lambda_l2=1.0, seed=20261205, num_threads=4, verbose=-1)
    m = lgb.train(params, lgb.Dataset(tr[FEATS].to_numpy(float), y), num_boost_round=n)
    return m.predict(te[FEATS].to_numpy(float))


def predict_change(D: Data, T: int, h: int, cfg, rows: pd.DataFrame) -> np.ndarray:
    """Predicted log change of CO2 from T to T + h for the scored `rows` (zeros = N0 when there is nothing to learn)."""
    learner, design, par = cfg
    tr = D.train(T, h)
    if len(tr) < 50:
        return np.zeros(len(rows))
    te = rows[["ntd_id"]].join(D.f(T), on="ntd_id").assign(covid_target=float(T + h in COVID))
    fit = _ridge_fit_predict if learner == "ridge" else _lgbm_fit_predict
    if design == "direct":
        return fit(tr, tr["y_direct"].to_numpy(), te, par)
    ok = tr["y_vrm"].notna() & tr["y_int"].notna()
    return fit(tr[ok], tr.loc[ok, "y_vrm"].to_numpy(), te, par) + fit(tr[ok], tr.loc[ok, "y_int"].to_numpy(), te, par)


def run_windows(D, spec, part, h, cfg, base):
    """Forecast every window of `part` for horizon h with config cfg. `base` = baseline rows (bt.baselines)."""
    out = []
    for T in spec["windows"][part][str(h)]:
        rows = base[(base.origin == T)].copy()
        rows["change"] = predict_change(D, T, h, cfg, rows)
        out.append(rows)
    return pd.concat(out, ignore_index=True)


def cmape(df, col):
    return bt.ape(df, col).mean()


# ---------------------------------------------------------------- main
def main():
    global FEATS
    p = bt.load_panel()
    spec = load_spec(panel=p)
    D = Data(p)
    FEATS = list(D.f(2017).columns) + ["covid_target"]
    OUT.mkdir(parents=True, exist_ok=True)
    base = {(part, int(h)): bt.run_baselines(p, origins, int(h))
            for part in ("practice", "test") for h, origins in spec["windows"][part].items()}

    # 1. choose the configuration per horizon on the practice windows (non-COVID targets)
    grid_rows, chosen, best_family = [], {}, {}
    for h in (1, 2, 3):
        b = base[("practice", h)]
        nc = ~b["covid"].to_numpy()
        n0 = cmape(b[nc], "N0")
        for cfg in GRID:
            r = run_windows(D, spec, "practice", h, cfg, b)
            for k in KS:
                r["M"] = r["N0"] * np.exp(k * r["change"])
                grid_rows.append({"horizon": h, "learner": cfg[0], "design": cfg[1], "param": str(cfg[2]), "k": k,
                                  "practice_cMAPE": cmape(r[nc], "M"), "practice_N0": n0, "rows": int(nc.sum())})
        g = pd.DataFrame([x for x in grid_rows if x["horizon"] == h])
        top = g.loc[g.practice_cMAPE.idxmin()]
        chosen[h] = top
        for fam, gg in g.groupby("learner"):
            best_family[(h, fam)] = gg.loc[gg.practice_cMAPE.idxmin()]
        print(f"h={h}: practice N0 {n0:.4f}; chosen {top.learner}/{top.design}/{top.param}/k={top.k} "
              f"-> {top.practice_cMAPE:.4f} ({top.practice_cMAPE / n0 - 1:+.1%})", flush=True)
    grid = pd.DataFrame(grid_rows)
    grid.round(5).to_csv(OUT / "practice_grid.csv", index=False)

    def cfg_of(row):
        par = float(row.param) if row.learner == "ridge" else tuple(int(x) for x in row.param.strip("()").split(","))
        return (row.learner, row.design, par)

    # 2. forecasts with the chosen configurations (practice for intervals, then test once); 80% range from earlier errors
    allf = []
    for h in (1, 2, 3):
        top = chosen[h]
        for part in ("practice", "test"):
            r = run_windows(D, spec, part, h, cfg_of(top), base[(part, h)])
            r["AI2"] = r["N0"] * np.exp(top.k * r["change"])
            for fam in ("ridge", "lgbm"):
                fb = best_family[(h, fam)]
                rf = run_windows(D, spec, part, h, cfg_of(fb), base[(part, h)])
                r[f"AI2_{fam}"] = rf["N0"] * np.exp(fb.k * rf["change"])
            r.insert(0, "part", part)
            allf.append(r)
    f = pd.concat(allf, ignore_index=True)
    f["logerr"] = np.log(f["co2_t"] / f["AI2"].where(f["AI2"] > 0))
    lo, hi = np.full(len(f), np.nan), np.full(len(f), np.nan)
    for i, r in f.iterrows():
        prior = f[(f.horizon == r.horizon) & (f.target_year <= r.origin) & ~f.covid & f.logerr.notna()]
        if len(prior) >= 100:
            q10, q90 = np.quantile(prior.logerr, [0.1, 0.9])
            lo[i], hi[i] = r.AI2 * np.exp(q10), r.AI2 * np.exp(q90)
    f["AI2_p10"], f["AI2_p90"] = lo, hi
    f.drop(columns=["change"]).to_parquet(OUT / "forecasts.parquet", index=False)

    # 3. scores
    M = ["N0", "N1", "N2", "AI2", "AI2_ridge", "AI2_lgbm"]
    sc = []
    for (part, h), g in f.groupby(["part", "horizon"]):
        for scope, s in [("all", g), ("non_covid", g[~g.covid])]:
            if part == "test" and scope == "non_covid":
                continue
            t = bt.scores(s, M).reset_index()
            t.insert(0, "scope", scope); t.insert(0, "horizon", h); t.insert(0, "part", part)
            iv = s[s.AI2_p10.notna()]
            t["coverage_80"] = np.where(t.method == "AI2", bt.coverage(iv, "AI2_p10", "AI2_p90") if len(iv) else np.nan, np.nan)
            t["rows_with_range"] = np.where(t.method == "AI2", len(iv), np.nan)
            sc.append(t)
    sc = pd.concat(sc, ignore_index=True)
    sc.round(5).to_csv(OUT / "scores.csv", index=False)

    summary = {"spec_sha256": spec["sha256"], "horizons": {}}
    for h in (1, 2, 3):
        t = f[(f.part == "test") & (f.horizon == h)]
        b = {m: cmape(t, m) for m in ("N0", "N1", "N2")}
        best = min(b, key=b.get)
        top = chosen[h]
        res = {"chosen": f"{top.learner}/{top.design}/{top.param}/k={top.k}", "practice_cMAPE": round(top.practice_cMAPE, 4),
               "practice_N0": round(top.practice_N0, 4), "rows": len(t), "best_baseline": best,
               "best_baseline_cMAPE": round(b[best], 4), "AI2_cMAPE": round(cmape(t, "AI2"), 4)}
        for m in ("AI2", "AI2_ridge", "AI2_lgbm"):
            res[f"{m}_vs_{best}"] = [round(v, 4) for v in bt.bootstrap_ratio(t, m, best)]
        if h == 3:
            res["AI2_vs_N1"] = [round(v, 4) for v in bt.bootstrap_ratio(t, "AI2", "N1")]
        tg = spec["targets"].get({1: "T1_primary", 2: "T2"}.get(h, ""), {})
        if tg:
            pt, l, u = res[f"AI2_vs_{best}"]
            res["target_min"], res["target_stretch"] = tg["minimum"], tg["stretch"]
            res["met_min"] = bool(pt <= tg["minimum"] and u < 0)
            res["met_stretch"] = bool(pt <= tg["stretch"] and u < 0)
        summary["horizons"][str(h)] = res
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    t = f[(f.part == "test") & f.horizon.isin([1, 2])]
    grp = []
    for col in ("size_class", "fuel_mix"):
        for (h, k), g in t.groupby(["horizon", col]):
            grp.append({"horizon": h, "group": col, "value": k, "n": len(g), **{m: cmape(g, m) for m in M}})
    pd.DataFrame(grp).round(5).to_csv(OUT / "by_group.csv", index=False)
    (f.groupby(["part", "horizon", "target_year"])
      .apply(lambda g: pd.Series({"n": len(g), **{m: cmape(g, m) for m in M}}), include_groups=False)
      .reset_index().round(5).to_csv(OUT / "by_year.csv", index=False))
    f[f.ntd_id == "10003"].drop(columns=["change"]).to_csv(OUT / "mbta.csv", index=False)

    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(sc[["part", "horizon", "scope", "method", "n", "cMAPE", "MAPE", "median_APE", "WAPE", "total_error",
              "coverage_80"]].round(4).to_string(index=False))
    print(json.dumps(summary, indent=1))
    print(pd.read_csv(OUT / "by_group.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
