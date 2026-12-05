"""AI 2 Phase 5.1: the baselines N0 / N1 / N2 on every backtest window of the frozen spec.

    python -m src.ai2.baselines

Reads its windows, scored rows and metrics from src/ai2/eval_spec.json (load_spec, which also checks the panel).
Baselines have nothing to tune, so scoring them on the test windows does not influence any model choice.

Writes data/interim/ai2_phase5_1/:
    forecasts.parquet       every scored agency-year with N0, N1, N2 and the actual CO2
    scores.csv              metrics per part (practice / test) x horizon x method
    by_year.csv             cMAPE per target year
    by_group.csv            cMAPE per size class and fuel-mix group (test, horizon 1 and 2)
    mbta.csv                MBTA (10003) forecasts vs actual
    summary.json            best baseline per horizon (the bar for T1 / T2)
"""
from __future__ import annotations

import json

import pandas as pd

from src.ai2 import backtest as bt
from src.ai2.eval_spec import load_spec
from src.ntd.io import ROOT

OUT = ROOT / "data" / "interim" / "ai2_phase5_1"
M = list(bt.BASELINES)


def run(spec: dict, p: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for part in ("practice", "test"):
        for h, origins in spec["windows"][part].items():
            d = bt.run_baselines(p, origins, int(h))
            d.insert(0, "part", part)
            parts.append(d)
    return pd.concat(parts, ignore_index=True)


def score_table(f: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (part, h), g in f.groupby(["part", "horizon"]):
        for scope, s in [("all", g), ("non_covid", g[~g["covid"]])]:
            if part == "test" and scope == "non_covid":
                continue                                   # test targets are never COVID years
            t = bt.scores(s, M).reset_index()
            t.insert(0, "scope", scope); t.insert(0, "horizon", h); t.insert(0, "part", part)
            rows.append(t)
    return pd.concat(rows, ignore_index=True)


def main():
    p = bt.load_panel()
    spec = load_spec(panel=p)
    f = run(spec, p)
    OUT.mkdir(parents=True, exist_ok=True)
    f.to_parquet(OUT / "forecasts.parquet", index=False)

    sc = score_table(f)
    sc.round(5).to_csv(OUT / "scores.csv", index=False)
    by_year = (f.groupby(["part", "horizon", "target_year"])
                .apply(lambda g: pd.Series({"n": len(g), **{m: bt.ape(g, m).mean() for m in M}}), include_groups=False)
                .reset_index())
    by_year.round(5).to_csv(OUT / "by_year.csv", index=False)
    t = f[f["part"].eq("test") & f["horizon"].isin([1, 2])]
    grp = []
    for col in ("size_class", "fuel_mix"):
        for (h, k), g in t.groupby(["horizon", col]):
            grp.append({"horizon": h, "group": col, "value": k, "n": len(g), **{m: bt.ape(g, m).mean() for m in M}})
    pd.DataFrame(grp).round(5).to_csv(OUT / "by_group.csv", index=False)
    f[f["ntd_id"] == "10003"].to_csv(OUT / "mbta.csv", index=False)

    test = sc[(sc["part"] == "test")]
    summary = {"spec_sha256": spec["sha256"], "best_baseline": {}}
    for h, g in test.groupby("horizon"):
        b = g.set_index("method")["cMAPE"]
        best = b.idxmin()
        tgt = spec["targets"].get({1: "T1_primary", 2: "T2"}.get(int(h), ""), {})
        summary["best_baseline"][str(h)] = {
            "method": best, "cMAPE": round(float(b[best]), 4), "rows": int(g["n"].iloc[0]),
            **({"model_must_reach_cMAPE_min": round(float(b[best]) * (1 + tgt["minimum"]), 4),
                "model_must_reach_cMAPE_stretch": round(float(b[best]) * (1 + tgt["stretch"]), 4)} if tgt else {})}
        for other in M:
            if other != best:
                summary["best_baseline"][str(h)][f"{best}_vs_{other}"] = [
                    round(v, 4) for v in bt.bootstrap_ratio(f[(f.part == "test") & (f.horizon == h)], best, other)]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    pd.set_option("display.width", 200)
    print(sc[["part", "horizon", "scope", "method", "n", "cMAPE", "MAPE", "median_APE", "WAPE", "total_error"]]
          .round(4).to_string(index=False))
    print(json.dumps(summary, indent=1))
    return f, sc, summary


if __name__ == "__main__":
    main()
