"""AI 2 Phase 5.0: the frozen evaluation specification ("pre-registration"), written BEFORE any Phase 5 model training.

    python -m src.ai2.eval_spec            # writes src/ai2/eval_spec.json (refuses to overwrite a different spec)

The JSON fixes the backtest windows (practice vs final test), which agency-years are scored, the baselines, the
metrics, the reporting groups, the success targets and the decision rules. It also records a fingerprint of the panel
it was written for. Phase 5.1–5.3 code must read its settings from this file (load_spec) instead of hard-coding them,
so the evaluation cannot drift after results are seen. The file carries a SHA-256 fingerprint of its own content.
The targets were calibrated on the practice windows only (target years <= 2022); the test windows were not looked at.
Rationale and definitions: docs/A2_phase5_0_success_criteria.md.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.ai2 import backtest as bt

SPEC_PATH = Path(__file__).with_name("eval_spec.json")

WINDOWS = {   # horizon -> forecast origins; target year = origin + horizon
    "practice": {"1": [2017, 2018, 2019, 2020, 2021], "2": [2017, 2018, 2019, 2020], "3": [2017, 2018, 2019]},
    "test": {"1": [2022, 2023, 2024], "2": [2021, 2022, 2023], "3": [2020, 2021, 2022]},
}

SPEC_BODY = {
    "version": "1.0",
    "frozen_on": "2026-12-05",
    "target": "yearly tailpipe CO2 (t) of an agency's bus service (modes MB + RB) from NTD reported fuel "
              "(panel column co2_t, Phase 4.1)",
    "windows": {
        **WINDOWS,
        "rule": "rolling origin: a forecast made at origin T may use only panel rows with report_year <= T",
        "practice_use": "choose the model, features and settings; targets 2018–2022",
        "test_use": "target years 2023–2025, scored once with the configuration frozen after practice; the chosen "
                    "configuration is refitted at each test origin on all years <= T",
        "covid": "target years 2020 and 2021 occur only in practice windows; they are reported with a flag and do not "
                 "count for model selection",
    },
    "scored_rows": {
        "rule": "agency-year (agency, origin T, horizon h) is scored when: the origin row and the target row are usable "
                "(Phase 4.1 cleaning), both lie in the same series segment (no gap, merger or reporting change "
                "between them), the agency has >= 3 usable years in T-4..T in that segment, and target CO2 > 0",
        "history_years": bt.HISTORY_YEARS, "min_history": bt.MIN_HISTORY,
        "same_rows_for_all_methods": True,
        "code": "src/ai2/backtest.py: eligible()",
    },
    "baselines": {
        "N0": "CO2 of the origin year (same as last year)",
        "N1": "ordinary least-squares straight line of CO2 on year over the usable years T-4..T of the segment, "
              "evaluated at T + h, floored at 0",
        "N2": "straight line of revenue miles x straight line of CO2 per revenue mile (same years), each floored at 0",
        "best_baseline": "for each horizon, the baseline with the lowest cMAPE on the same test rows",
        "code": "src/ai2/backtest.py: baselines()",
    },
    "metrics": {
        "cMAPE": "primary: mean over scored rows of min(|forecast - actual| / actual, 1.0)",
        "why_capped": "fleets converting to battery-electric approach 0 t CO2; one such row can reach 20,000% error, "
                      "and in practice the top 1% of rows made 57% of the uncapped MAPE",
        "MAPE": "uncapped mean absolute % error (reported, as in the SRS wording)",
        "median_APE": "median absolute % error",
        "WAPE": "sum |forecast - actual| / sum actual (weights large agencies)",
        "MAE_t": "mean absolute error in tonnes",
        "total_error": "sum forecast / sum actual - 1 over the scored rows (national-total check)",
        "coverage_80": "share of scored rows with p10 <= actual <= p90",
        "improvement": "cMAPE_model / cMAPE_baseline - 1 (negative = better)",
        "significance": "bootstrap over agencies (1,000 resamples, seed 20261205; an agency's rows move together): "
                        "the 95% interval of the improvement must lie entirely below 0",
    },
    "groups": {
        "size_class": "active buses at the origin: 10-50, 51-250, >250",
        "fuel_mix": "at the origin, from reported fuel: electric (>= 20% of active buses battery-electric), "
                    "CNG (>= 50% of CO2), diesel (>= 80% from diesel, biodiesel, renewable diesel), "
                    "gasoline (>= 50% from gasoline/LPG), else mixed",
        "target_year": "each of 2023, 2024, 2025",
        "mbta": "NTD ID 10003 worked example: history vs forecast",
    },
    "targets": {
        "status": "proposed; to be agreed with the supervisor",
        "T1_primary": {"metric": "cMAPE", "horizon": 1, "scope": "test windows (targets 2023–2025)",
                       "vs": "best_baseline", "minimum": -0.05, "stretch": -0.10},
        "T2": {"metric": "cMAPE", "horizon": 2, "scope": "test windows (targets 2023–2025)",
               "vs": "best_baseline", "minimum": -0.05, "stretch": -0.10},
        "T3": {"metric": "coverage_80", "horizon": 1, "scope": "test windows",
               "minimum": [0.75, 0.85], "stretch": [0.78, 0.82], "also_reported": "horizon 2"},
        "T4": {"metric": "cMAPE", "horizon": 3, "scope": "test windows",
               "rule": "a 3-year forecast is shown in the platform only if it beats N0 and N1 under the significance rule"},
        "T5": {"metric": "all", "scope": "every size class and fuel-mix group, horizon 1",
               "minimum": "reported; no size class worse than N0 without explanation",
               "stretch": "model beats N0 in every size class and fuel-mix group with >= 30 rows"},
        "T6": {"metric": "total_error", "horizon": 1, "scope": "test windows",
               "minimum": "reported", "stretch": "|total_error| no larger than N0's"},
    },
    "decision_rules": [
        "A target is met only if the point estimate reaches it AND the bootstrap rule shows the improvement is real.",
        "If T1 fails, the platform shows the best baseline as the 1-2 year outlook, labelled as a simple projection, "
        "and the result is reported honestly.",
        "The 80% range is shown to users only if its coverage on the practice windows (non-COVID targets) is 75-85%.",
        "Results are reported with every metric above, by group, also when targets are missed.",
        "If the panel is rebuilt and its fingerprint changes, the spec is not edited: a new spec version is written "
        "and the reason documented.",
    ],
}


def practice_reference(p) -> dict:
    """Baseline cMAPE on the practice windows (non-COVID targets): the context the targets were set from."""
    out = {}
    for h, origins in WINDOWS["practice"].items():
        d = bt.run_baselines(p, origins, int(h))
        d = d[~d["covid"]]
        s = bt.scores(d, bt.BASELINES)
        out[h] = {"rows": int(len(d)), "target_years": sorted(int(y) for y in d["target_year"].unique()),
                  **{m: round(float(s.loc[m, "cMAPE"]), 4) for m in bt.BASELINES}}
    return out


def fingerprint(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def build_spec(p) -> dict:
    body = {**SPEC_BODY, "panel_fingerprint": bt.panel_fingerprint(p), "practice_reference": practice_reference(p)}
    return {**body, "sha256": fingerprint(body)}


def load_spec(path: Path = SPEC_PATH, panel=None) -> dict:
    """Load the frozen spec; refuse it if it was edited, or if `panel` is given and is not the panel it was frozen on."""
    spec = json.loads(path.read_text())
    body = {k: v for k, v in spec.items() if k != "sha256"}
    if fingerprint(body) != spec["sha256"]:
        raise ValueError(f"{path} was edited after freezing (fingerprint mismatch)")
    if panel is not None and bt.panel_fingerprint(panel) != spec["panel_fingerprint"]:
        raise ValueError("the panel differs from the one the spec was frozen on; write a new spec version")
    return spec


if __name__ == "__main__":
    spec = build_spec(bt.load_panel())
    if SPEC_PATH.exists() and json.loads(SPEC_PATH.read_text()).get("sha256") != spec["sha256"]:
        raise SystemExit(f"{SPEC_PATH} already exists with a different content: a frozen spec is not overwritten. "
                         "Create a new version deliberately and document why.")
    SPEC_PATH.write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(spec["practice_reference"], indent=1))
    print("panel:", spec["panel_fingerprint"][:16], "| spec sha256:", spec["sha256"])
