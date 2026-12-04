# AI Pipeline 1 — Proof of Concept: Baselines and a First Speed Model on the 5-Route Sample

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24DSAI)
**Pipeline:** AI 1 — Real-world bus speed model
**Milestone:** Proof of concept — "a baseline model on a data sample" (proposal; due 10 Dec 2026)
**Author:** Omar Hazem
**Date:** 2 Dec 2026
**Code:** `src/ai1/poc.py` (run: `python -m src.ai1.poc`), tests in `tests/test_ai1_poc.py`
**Demo notebook:** `notebooks/poc/ai1_poc.ipynb` (reads the saved results; runs in seconds)
**Data:** Phase 1.1 segment table, 5-route sample (`docs/A1_phase1_1.md`)

---

## 1. Summary

**The proof of concept works.** On a year it never saw (2025), learned methods predict the actual run time of a
bus segment **27% more accurately than the timetable** that gtfs2emis uses today: 62.4 s mean absolute error per
segment trip against 85.7 s. A first LightGBM model with a 10th–90th percentile range is in place, and its range
holds **81% of real trips** — inside the 75–85% target.

| Method (test year 2025) | MAE per segment trip | vs. timetable | Error in km/h (length-weighted) |
|---|---|---|---|
| B0 timetable (gtfs2emis today) | 85.7 s | — | 5.2 |
| B1 ratio (the plan's B1: timetable ÷ historical factor) | 87.0 s | **+1.5%** (worse) | 5.4 |
| B2 generic lookup (no segment history) | 73.4 s | −14.4% | 5.1 |
| B1 time (historical median travel time) | 64.0 s | −25.3% | 3.9 |
| **LightGBM** (history version) | **62.4 s** | **−27.1%** | **3.9** |

**Against the draft success criteria (implementation plan, Phase 2.0):**

| Criterion | PoC result | Met? |
|---|---|---|
| Test MAE ≥ 10% below B1 | 2.4% below B1 *time*; 28.2% below B1 *ratio* | ⚠️ depends on which B1 (section 6) |
| 10th–90th range holds 75–85% of actual values | 81.3% (mid-route 80.7%, last segment 85.4%) | ✅ |
| No-history version beats B0 and B2 on held-out routes | Overall yes (76.4 s vs 85.7 / 83.5 s); per route it beats B0 on 5 of 5 and B2 on 2 of 5 | ⚠️ partly |
| Errors reported by rush hour, midday, night, bad weather | By hour, day type, month, route and mid-route vs last segment; weather comes in Phase 1.2 | ⚠️ weather pending |

**What this shows.** (1) The timetable can be beaten by a wide margin on unseen data. (2) Predicting the
**travel time** works and predicting the **speed factor** does not: B1 ratio is worse than the timetable itself,
confirming Phase 1.0. (3) Without new information, a model barely beats a good lookup of past travel times —
LightGBM wins in every month of 2025 and at every time-of-day band, but only by 2–5%. Closing the gap to the 10%
target is what Phase 1.2's features (weather, calendar, road type, recent behaviour) are for.

---

## 2. Setup

| | |
|---|---|
| Data | 5 routes (1, 28, 39, 66, 111), 12.4 M segment trips, Jan 2022 – Dec 2025 |
| Split by time (plan, Phase 2.1) | Train Jan 2022 – Jun 2024 (7.75 M) · validation Jul – Dec 2024 (1.54 M) · **test 2025 (3.10 M)**, scored once |
| Target | Actual run time of the segment, seconds (Phase 1.0 recommendation) |
| Metrics | MAE per segment trip (s); bias = mean(prediction − actual); km/h error weighted by segment length; coverage of the 10th–90th range |

**Methods**

| Method | How it predicts a segment trip |
|---|---|
| B0 timetable | The scheduled run time |
| B1 ratio | Scheduled time ÷ median speed factor of the segment × day type × hour in training |
| B1 time | Median actual time of the segment × day type × hour in training |
| B2 generic | Scheduled time × median (actual ÷ scheduled) by last-segment flag, timetable-speed band (8 bands), day type and hour — no segment history |
| LightGBM, history | Three quantile models (10th, 50th, 90th percentile) on the table's own columns: segment id, hour, day type, month, weekday, scheduled time, distance, timetable speed, stops in between, position in the trip, first/last flags, merged timepoints |
| LightGBM, no history | Same without segment id and direction; each route held out in turn (trained on the other four, tested on the held-out route in 2025) |

Lookups need at least 20 training trips per key, then fall back to segment × day type, then segment, then the
timetable; in 2025, 98.9% of test segments found a full segment × day type × hour key and 1.1% had no history
(new segments) and fell back to the timetable. LightGBM was trained on a 2 M-row random sample of the training
period and early-stopped on the validation period (same results as with 3 M rows).

---

## 3. Results on the test year (2025)

![MAE by method, mid-route and last segment](figures/ai1_poc_mae_by_part.png)

| Part of the trip | B0 | B1 ratio | B2 | B1 time | LightGBM |
|---|---|---|---|---|---|
| Mid-route (2.74 M) | 73.8 s | 86.4 s (+17%) | 73.7 s (0%) | **62.9 s (−15%)** | 63.5 s (−14%) |
| Last segment (0.36 M) | 175.1 s | 91.2 s (−48%) | 70.8 s (−60%) | 71.9 s (−59%) | **54.8 s (−69%)** |

- **Last segment:** the timetable is off by almost 3 minutes per trip (its padding: bias +151 s). Every learned
  method removes most of that; LightGBM is best by a clear margin (−24% vs B1 time).
- **Mid-route:** B1 time and LightGBM tie (63 s); the timetable is 74 s. B2 cannot improve mid-route without
  segment history.
- **B1 ratio is worse than the timetable mid-route (+17%)**: a historical factor applied to a revised timetable
  double-counts the revision. This is the clearest evidence for predicting travel time, not the factor.

![MAE by month and by weekday hour](figures/ai1_poc_mae_month_hour.png)

**Stable over the year and the day.** LightGBM beats B1 time in all 12 months of 2025 and both beat the timetable
by 20–30 points every month. By time of day (weekday MAE):

| | AM peak 7–9 | Midday 10–14 | PM peak 15–18 | Other hours |
|---|---|---|---|---|
| B0 timetable | 94.0 s | 91.0 s | 107.3 s | 73.5 s |
| B1 time | 71.1 s | 71.3 s | 80.3 s | 52.8 s |
| LightGBM | **69.9 s** | **67.7 s** | **78.8 s** | **51.5 s** |

**By route:**

| Route | B0 | B1 ratio | B2 | B1 time | LightGBM |
|---|---|---|---|---|---|
| 1 | 76.0 s | 92.8 s | 64.8 s | **58.1 s** | 59.1 s |
| 28 | 88.5 s | 79.1 s | 67.0 s | **58.3 s** | 59.5 s |
| 39 | 63.4 s | 69.6 s | 59.6 s | **50.9 s** | 52.2 s |
| 66 | 127.3 s | 141.7 s | 105.1 s | 112.3 s | **99.6 s** |
| 111 | 76.7 s | 63.5 s | 72.1 s | **48.3 s** | 48.5 s |

Route 66 — the route whose timetable MBTA revised in Apr–May 2024 and Apr–May 2025 (Phase 1.0, 6.7) — is where the
model helps most (−11% vs B1 time); elsewhere the two are within 1–2 s.

**Day type:** weekday 64.3 s (B1 time 66.1, B0 88.3), Saturday 58.2 s (58.5, 79.2), Sunday 54.3 s (55.0, 74.2).

### One trip

![One trip of route 1 in 2025](figures/ai1_poc_one_trip.png)

Route 1 inbound, Wednesday 12 March 2025, 07:44 — a slow trip (45 min actual vs 40 scheduled; the model predicted
35). The model gets the padded last segment right (60 s predicted, 33 s actual, timetable 180 s) and most
mid-route segments, but no method could know about the 10-minute first segment; 4 of 8 actual times fall inside
the range. Day-specific delays like this are what weather and recent-behaviour features should help with.

### The range (10th–90th percentile)

| | Share of actual times inside | Median width |
|---|---|---|
| LightGBM, history, all test segments | **81.3%** | 175 s |
| … mid-route | 80.7% | 173 s |
| … last segment | 85.4% | 185 s |
| LightGBM, no history, held-out routes | 73.1% | 201 s |

The history version is well calibrated (target 75–85%). The no-history version is slightly over-confident on
routes it has never seen.

---

## 4. Routes the model has never seen (no-history version)

For new or changed routes, fleet scenarios and other cities (Cairo) there is no segment history, so B1 cannot be
used. Each route was held out in turn; the model and B2 were fitted on the other four routes.

![Held-out routes](figures/ai1_poc_heldout_routes.png)

| Held-out route | B0 | B2 | LightGBM, no history |
|---|---|---|---|
| 1 | 76.0 s | **67.9 s** | 74.5 s |
| 28 | 88.5 s | **69.4 s** | 70.5 s |
| 39 | 63.4 s | 60.9 s | **60.3 s** |
| 66 | 127.3 s | **105.8 s** | 111.9 s |
| 111 | 76.7 s | 106.1 s | **69.4 s** |
| **All** | 85.7 s | 83.5 s | **76.4 s (−10.8% vs B0)** |

The model beats the timetable on every held-out route and beats B2 overall, mainly because B2 breaks down on
route 111 (its bridge segments look unlike the other routes'). On three routes the simple B2 lookup is still
better. With only four training routes this is the expected weak spot; Phase 2 trains on ~150 routes and adds road
features from OpenStreetMap, which describe a segment without needing its history.

---

## 5. What the model uses, and a warning from the validation period

![Feature importance](figures/ai1_poc_feature_importance.png)

The segment id carries 78% of the model's gain, scheduled time 10%, hour 7%, distance 2%. In other words the model
is mostly a smarter version of the B1 lookup — which is why it beats B1 only narrowly. It has no information yet
about weather, holidays, roads or the last few weeks.

**Validation period (Jul – Dec 2024):** LightGBM 68.6 s, B2 74.2 s, B1 time 80.5 s, B0 81.8 s. B1 time is barely
better than the timetable here, and *worse* than it in September–November 2024 (e.g. route 28: 83 s vs 74 s). In
those months buses on these routes ran much slower than in any earlier period: B1, built on 2022 – mid-2024,
predicted 40–50 s too fast per segment, while MBTA's Aug–Sep 2024 timetable revision had just added running time.
Two lessons: **history goes stale**, so the planned "recent behaviour" features (last 4 weeks) matter; and early
stopping on this unusual period stopped the model after only ~30 trees, so the PoC model is deliberately simple.
Phase 2 will tune it properly (Optuna) and retrain on train + validation before testing, which already helps
B1 (61.8 s with train + validation history vs 64.0 s).

---

## 6. Decisions needed

| # | Question | Recommendation |
|---|---|---|
| 1 | Which B1 does the SRS target refer to? The plan's B1 is a mean speed factor (B1 ratio); Phase 1.0 and this PoC show a travel-time lookup (B1 time) is much stronger | Use **B1 time** as the baseline to beat (the honest bar). The model then needs Phase 1.2 features to reach −10%; against B1 ratio the criterion is already met (−28%) but meaningless |
| 2 | Target variable | **Actual travel time / speed**, converted to a factor only when plugging into gtfs2emis (Phase 3.1) |
| 3 | Held-out-route criterion | Judge on all routes in Phase 2 (~150 training routes), and report per route type |

---

## 7. Next steps

| Step | When |
|---|---|
| Present this PoC (demo notebook `notebooks/poc/ai1_poc.ipynb`) | 10 Dec 2026 |
| Phase 1.2 features: calendar (holidays, school terms), weather (NOAA hourly, Boston Logan), road type (OpenStreetMap), recent behaviour (previous 4 weeks, strictly before the row's date), per-day sanity check | Dec 2026 |
| Phase 2: baselines and model on all routes, Optuna tuning, MLflow tracking, retrain on train + validation, error tables by weather | Dec 2026 – Feb 2027 |

---

## Appendix — Reproducing the results

```bash
pip install lightgbm nbconvert                         # added to the venv for this PoC
python -m src.ai1.poc                                  # ~2.5 min; peak ~2.9 GB RAM
python -m pytest tests/                                # 12 unit tests
jupyter nbconvert --to notebook --execute --inplace notebooks/poc/ai1_poc.ipynb
```

On this laptop (14 GB RAM, ~4–5 GB free) run the PoC under a memory cap so it can never take the desktop down:
`systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0 -E POLARS_MAX_THREADS=6 venv/bin/python -m src.ai1.poc`.

- **Outputs:** `data/interim/ai1_poc/segments_sample5/`: score tables (`test_*.parquet`, `val_overall.parquet`,
  `heldout_routes_*.parquet`, `feature_importance.parquet`), `test_predictions.parquet` (every 2025 segment trip with
  all predictions), the three LightGBM models (`lgbm_hist_p10/p50/p90.txt`) with `segment_codes.parquet`, and
  `run.json` (split sizes, parameters, trees, runtime). Figures in `data/interim/ai1_poc/figures/` (copies in
  `docs/figures/ai1_poc_*.png`).
- **Memory:** the table is loaded month by month with compact types (631 MB), the splits are zero-copy slices, and
  lookups group on packed integer keys.
