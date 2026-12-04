"""AI 1 Phase 2.0: the frozen evaluation specification ("pre-registration"), written BEFORE any Phase 2 training.

    python -m src.ai1.eval_spec            # writes src/ai1/eval_spec.json (refuses to overwrite a different spec)

The JSON fixes the data split, the held-out routes, the baselines, the metrics, the reporting groups, the success
targets and the decision rules. Phase 2 code must read its settings from this file (load_spec) instead of hard-coding
them, so the evaluation cannot drift after results are seen. The file carries a SHA-256 fingerprint of its content.
Rationale and definitions: docs/A1_phase2_0_success_criteria.md.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from src.common.provenance import INTERIM

SPEC_PATH = Path(__file__).with_name("eval_spec.json")
ROUTES_SUMMARY = INTERIM / "ai1_phase2" / "routes_summary.parquet"   # per GTFS route: type, rows per period
SEED = 20261204
HELDOUT_SHARE = 0.20
MIN_ROWS = 1000                       # a route needs >= 1,000 segment trips in train AND in test to be eligible
POC_ROUTES = ["1", "28", "39", "66", "111"]   # 5-route sample already examined (PoC, Phase 1.2): never held out

SPEC_BODY = {
    "version": "1.0",
    "frozen_on": "2026-12-04",
    "target": "actual segment travel time in seconds (act_run_s); speed derived as dist_m / time",
    "split": {
        "train": ["2022-01-01", "2024-06-30"],
        "validation": ["2024-07-01", "2024-12-31"],
        "test": ["2025-01-01", "2025-12-31"],
        "covid_2020_2021": "excluded by default; one experiment may add them with a flag, kept only if validation improves",
        "test_rule": "the test year is scored once, with the frozen final model, after model selection on validation; "
                     "the selected configuration may be retrained on train + validation before the test",
    },
    "baselines": {
        "B0": "timetable: predicted time = scheduled run time (what gtfs2emis uses today)",
        "B1_time": "median actual run time of the same segment x day type x hour in the fitting period; "
                   "fallback: segment x day type, then segment, then B0; at least 20 trips per key",
        "B1_ratio": "scheduled run time / median speed factor (scheduled / actual) of the same segment x day type x hour "
                    "in the fitting period (the implementation plan's original B1); same fallbacks",
        "B2": "scheduled run time x median (actual / scheduled) by last-segment flag x timetable-speed band x day type x hour; "
              "no segment history; fitted only on routes that are not held out",
    },
    "metrics": {
        "MAE_s": "mean over test segment trips of |predicted - actual| in seconds (primary)",
        "RMSE_s": "square root of the mean squared error in seconds",
        "MAPE": "mean over test segment trips of |predicted - actual| / actual",
        "speed_MAE_kmh_w": "sum(dist_m * |v_pred - v_actual|) / sum(dist_m), v = 3.6 * dist_m / time (km/h, length-weighted)",
        "coverage_p10_p90": "share of test segment trips with p10 <= actual <= p90",
        "improvement": "MAE_model / MAE_baseline - 1 (negative = better)",
        "significance": "bootstrap over service days (1,000 resamples): the 95% interval of the improvement must lie "
                        "entirely below 0 for an improvement to count",
    },
    "groups": {
        "hour_band": {"early 05-06": [5, 6], "AM peak 07-09": [7, 8, 9], "midday 10-14": [10, 11, 12, 13, 14],
                      "PM peak 15-18": [15, 16, 17, 18], "evening 19-22": [19, 20, 21, 22],
                      "night 23-04": [23, 0, 1, 2, 3, 4]},
        "day_type": ["Weekday", "Saturday", "Sunday"],
        "route_type": ["frequent", "local", "commuter", "other"],
        "segment_part": ["mid-route", "last segment"],
        "weather": {"snow": "snowing or snow in the last 24 h", "heavy rain": "precipitation >= 2.5 mm in the hour",
                    "light rain": "0 < precipitation < 2.5 mm", "dry": "no precipitation"},
        "silver_line": "reported separately (low data coverage)",
    },
    "targets": {
        "status": "proposed; to be agreed with the supervisor",
        "T1_primary": {"metric": "MAE_s", "model": "history version", "scope": "test 2025, all non-held-out routes",
                       "vs": "B1_time", "minimum": -0.10, "stretch": -0.15},
        "T2": {"metric": "MAE_s", "model": "history version", "scope": "test 2025, all non-held-out routes",
               "vs": "B1_ratio", "minimum": -0.10, "stretch": -0.15,
               "note": "the implementation plan's original criterion; reported alongside T1"},
        "T3": {"metric": "MAE_s", "model": "history version", "scope": "test 2025, all non-held-out routes",
               "vs": "B0", "minimum": -0.25, "stretch": -0.35},
        "T4": {"metric": "coverage_p10_p90", "model": "history version", "scope": "test 2025",
               "minimum": [0.75, 0.85], "stretch": [0.78, 0.82]},
        "T5": {"metric": "MAE_s", "model": "no-history version", "scope": "test 2025, held-out routes",
               "vs": ["B0", "B2"], "minimum": "lower than both", "stretch": "-0.15 vs B0"},
        "T6": {"metric": "all", "scope": "every reporting group", "minimum": "reported; no group worse than B0 without explanation",
               "stretch": "model beats B1_time in every group"},
    },
    "decision_rules": [
        "A target is met only if the point estimate reaches it AND the bootstrap rule shows the improvement is real.",
        "If T1/T3 fail, the platform keeps timetable (B0) or historical (B1_time) speeds as the default speed source and the result is reported honestly.",
        "The 10th-90th range is shown to users as uncertainty only if its validation coverage is within 75-85%.",
        "Headline results are reported twice: all non-held-out routes, and the same excluding the 5 sample routes examined during the proof of concept.",
        "Routes that appear only in 2025 (new routes) are scored with the no-history version as an additional new-route test.",
    ],
}


def build_routes_summary(name: str = "segments") -> pl.DataFrame:
    """Per GTFS route: route type, Silver Line flag and segment trips in the train / validation / test periods,
    from the Phase 1.2 feature table (reads 4 columns only)."""
    from datetime import date
    from src.ai1.features import OUT as FEATURES
    f = pl.scan_parquet(FEATURES / name / "month=*" / "features.parquet").select(
        "gtfs_route_id", "service_date", "route_type", "silver_line")
    r = (f.group_by("gtfs_route_id").agg(
            route_type=pl.col("route_type").first(), silver=pl.col("silver_line").any(),
            n_train=(pl.col("service_date") < date(2024, 7, 1)).sum(),
            n_val=pl.col("service_date").is_between(date(2024, 7, 1), date(2024, 12, 31)).sum(),
            n_test=(pl.col("service_date") >= date(2025, 1, 1)).sum())
         .collect().sort("n_test", descending=True))
    ROUTES_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    r.write_parquet(ROUTES_SUMMARY)
    return r


def select_heldout(routes: pl.DataFrame, seed: int = SEED, share: float = HELDOUT_SHARE) -> dict:
    """Stratified random choice of held-out routes: within each route type x size tercile, round(share x n) routes
    (at least 1 per stratum), among eligible routes that are not in the proof-of-concept sample."""
    r = routes.with_columns(eligible=(pl.col("n_train") >= MIN_ROWS) & (pl.col("n_test") >= MIN_ROWS))
    cand = r.filter(pl.col("eligible") & ~pl.col("gtfs_route_id").is_in(POC_ROUTES))
    # size tercile by rank of 2025 rows (plain arithmetic, so the choice does not depend on library versions)
    cand = cand.sort("n_test", "gtfs_route_id").with_columns(
        size=pl.Series(["small", "medium", "large"])[(np.arange(cand.height) * 3 // cand.height).tolist()])
    rng = np.random.default_rng(seed)
    held = []
    for (rtype, size), g in cand.sort("gtfs_route_id").group_by(["route_type", "size"], maintain_order=True):
        ids = g["gtfs_route_id"].to_list()
        k = max(1, round(share * len(ids)))
        held += sorted(rng.choice(ids, size=min(k, len(ids)), replace=False).tolist())
    return {
        "heldout_routes": sorted(held, key=lambda x: (len(x), x)),
        "new_routes_2025_only": sorted(r.filter((pl.col("n_train") == 0) & (pl.col("n_test") > 0))["gtfs_route_id"].to_list()),
        "train_only_routes": sorted(r.filter((pl.col("n_train") > 0) & (pl.col("n_test") == 0))["gtfs_route_id"].to_list()),
        "poc_sample_routes": POC_ROUTES,
        "rule": f"stratified by route type x size tercile (2025 rows), {int(share * 100)}% per stratum, seed {seed}; "
                f"eligible = >= {MIN_ROWS} segment trips in train and in test; PoC sample routes excluded",
    }


def fingerprint(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def build_spec(routes: pl.DataFrame) -> dict:
    body = {**SPEC_BODY, "routes": select_heldout(routes)}
    return {**body, "sha256": fingerprint(body)}


def load_spec(path: Path = SPEC_PATH) -> dict:
    """Load the frozen spec and refuse it if its content no longer matches its fingerprint."""
    spec = json.loads(path.read_text())
    body = {k: v for k, v in spec.items() if k != "sha256"}
    if fingerprint(body) != spec["sha256"]:
        raise ValueError(f"{path} was edited after freezing (fingerprint mismatch)")
    return spec


if __name__ == "__main__":
    routes = pl.read_parquet(ROUTES_SUMMARY) if ROUTES_SUMMARY.exists() else build_routes_summary()
    spec = build_spec(routes)
    if SPEC_PATH.exists() and json.loads(SPEC_PATH.read_text()).get("sha256") != spec["sha256"]:
        raise SystemExit(f"{SPEC_PATH} already exists with a different content: a frozen spec is not overwritten. "
                         "Create a new version deliberately and document why.")
    SPEC_PATH.write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    rt = spec["routes"]
    print(f"held-out routes ({len(rt['heldout_routes'])}): {rt['heldout_routes']}")
    print("new 2025-only routes:", rt["new_routes_2025_only"], "| train-only:", rt["train_only_routes"])
    print("sha256:", spec["sha256"])
