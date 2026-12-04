# AI Pipeline 1 — Phase 2.0: Success Criteria (frozen before training)

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Pipeline:** AI 1 — Real-world bus speed model
**Phase:** 2.0 — Success criteria, written before any Phase 2 model is trained
**Author:** Omar Hazem
**Date:** 4 Dec 2026
**Machine-readable version:** `src/ai1/eval_spec.json` (fingerprint `5393e57e4b15438eae2e50252b85663679fdc62101ec2f8c12b8fe7776c970bc`)
**Code:** `src/ai1/eval_spec.py` (builds and checks the spec), `src/ai1/metrics.py` (metric definitions), tests in `tests/test_ai1_eval_spec.py`

---

## 1. Why this document exists

The implementation plan (page 5) says: *"Write the success criteria into the SRS before training (Phase 2.0), so the
results cannot be tuned to look good."* The SRS (Section 6A.2-C) gives the headline targets. This document freezes the
**exact rules** behind them, so nothing can be adjusted after results are seen:
- the data split and the routes set aside
- the baselines and how every number is calculated
- the groups errors are reported for
- the pass/fail rules

Phase 2 code reads its settings from `src/ai1/eval_spec.json`. That file carries a fingerprint, and the code refuses to
load it if it has been edited (tested). Any change has to be a new, documented version.

**Status of the numeric targets:** proposed; to be agreed with the supervisor (as in the implementation plan).

---

## 2. What is predicted

The **actual travel time of a timepoint-to-timepoint segment trip, in seconds**. Speed is derived as distance ÷ time,
and the speed factor for gtfs2emis as scheduled ÷ predicted time.

Why time and not the speed factor: Phase 1.0 showed that MBTA timetable revisions shift the factor even when real
speeds barely change (`docs/A1_phase1.md`, section 6.7).

---

## 3. Data split (frozen)

| Set | Period | Use |
|---|---|---|
| Training | 1 Jan 2022 – 30 Jun 2024 | Fit models and baselines |
| Validation | 1 Jul – 31 Dec 2024 | Tuning, feature choice, early stopping, range calibration |
| **Test** | **1 Jan – 31 Dec 2025** | **Scored once**, with the frozen final model, after model selection |

- The selected configuration may be retrained on training + validation before the test (as in the plan).
- 2020–2021 (COVID) are left out by default. One experiment may add them with a COVID flag; they are kept only if
  validation error improves.
- Data: the Phase 1.1/1.2 feature table, `data/features/ai1/segments/` (84.1 M segment trips, 150 GTFS routes).

---

## 4. Routes set aside (frozen)

To test whether the model works on routes it has never seen (new routes, scenarios, other cities such as Cairo), about
20% of routes are removed from training entirely.

**Eligible routes:** at least 1,000 segment trips in the training period **and** in 2025. That is 147 of 150 routes.

**Excluded from the draw:** the 5 proof-of-concept routes (1, 28, 39, 66, 111). Their 2025 results were already looked
at, so they cannot serve as unseen routes.

**How they were chosen:** at random, with a fixed seed (20261204), separately within each route type × size group
(size = tercile of 2025 trips). This way small and large routes of every type are represented.

**Held-out routes (29):** 21, 31, 32, 40, 43, 62, 65, 69, 78, 83, 85, 88, 90, 91, 94, 97, 104, 105, 108, 216, 230, 424,
429, 439, 451, 504, 554, 746, 749.

| Route type | Routes | Held out | Held-out 2025 trips |
|---|---|---|---|
| Local | 104 | 20 | 2.12 M |
| Frequent | 24 | 4 | 1.18 M |
| Commuter | 15 | 4 | 0.11 M |
| Other | 7 | 1 | 0.01 M |
| **Total** | **150** | **29** | **3.42 M (15.7% of 2025)** |

**Rules for the held-out routes:**
- **All rows** of these routes are removed from training and validation, from the B1 and B2 lookups, from any
  statistic computed from travel times, and from tuning.
- They are used only to test the **no-history** model in 2025.
- Two Silver Line routes (746, 749) are among them and are also reported separately.

**Extra new-route test:** routes **712 and 713** exist only in 2025 (no training data). They are genuinely new routes
and are scored with the no-history model as well. Route 117 has no 2025 data and is used for training only.

---

## 5. Baselines

| Baseline | Prediction | Role |
|---|---|---|
| **B0** | The scheduled run time (timetable) | What gtfs2emis uses today. Beating it shows the main problem is solved. |
| **B1 time** | Median actual run time of the same segment × day type × hour in the fitting period | **Main bar.** Beating it shows the AI adds value beyond a simple look-up of the past. |
| **B1 ratio** | Scheduled time ÷ median speed factor of the same segment × day type × hour | The implementation plan's original B1, reported alongside. |
| **B2** | Scheduled time × median (actual ÷ scheduled) by last-segment flag × timetable-speed band × day type × hour; no segment history; fitted on non-held-out routes only | Fair bar for routes with no history |

B1 lookups need at least 20 trips per key, then fall back to segment × day type, then segment, then B0.

**Why two versions of B1.** The plan defined B1 as an average speed factor (B1 ratio). Phase 1.0 and the proof of
concept showed this version breaks when MBTA revises a timetable: on the 5-route test it was even worse than the
timetable (87.0 s vs 85.7 s MAE), while the travel-time version reached 64.0 s. So B1 time is the main bar; it is the
**harder** one to beat. B1 ratio stays as a second criterion so the plan's original definition is still checked.

---

## 6. Metrics (exact definitions, implemented in `src/ai1/metrics.py`)

| Metric | Definition |
|---|---|
| **MAE (primary)** | Mean over test segment trips of \|predicted − actual\|, in seconds |
| RMSE | √ mean of squared errors, in seconds |
| MAPE | Mean of \|predicted − actual\| ÷ actual |
| Speed error (km/h) | Σ distance × \|v_predicted − v_actual\| ÷ Σ distance, with v = 3.6 × distance ÷ time (length-weighted) |
| Range coverage | Share of test trips with 10th percentile ≤ actual ≤ 90th percentile |
| Improvement | MAE_model ÷ MAE_baseline − 1 (negative = better; −0.10 = 10% lower error) |
| "Not luck" check | Bootstrap over service days, 1,000 resamples: the 95% interval of the improvement must lie entirely below 0 |

---

## 7. Success targets

| # | Test | Scope | Minimum | Stretch |
|---|---|---|---|---|
| **T1 (primary)** | History model vs **B1 time** (MAE) | 2025, all non-held-out routes | **≥ 10% lower** | ≥ 15% lower |
| T2 | History model vs **B1 ratio** (MAE) | Same | ≥ 10% lower | ≥ 15% lower |
| T3 | History model vs **B0 timetable** (MAE) | Same | ≥ 25% lower | ≥ 35% lower |
| T4 | Coverage of the 10th–90th range | 2025 | 75–85% | 78–82% |
| T5 | No-history model vs **B0 and B2** (MAE) | 2025, the 29 held-out routes | Lower than both | ≥ 15% lower than B0 |
| T6 | Errors in every reporting group (section 8) | 2025 | Reported; no group worse than B0 without an explanation | Model beats B1 time in every group |

**For reference (5 sample routes, already seen, not part of the test):** Phase 1.2 reached −11.7% vs B1 time, −35% vs
B1 ratio and −34% vs B0. These figures show the targets are realistic, not that they will be met on all routes.

---

## 8. Reporting groups

Errors are reported for each of these groups, so a good average cannot hide a group where the model fails:

| Group | Values |
|---|---|
| Time of day | early 05–06 · AM peak 07–09 · midday 10–14 · PM peak 15–18 · evening 19–22 · night 23–04 |
| Day type | Weekday · Saturday · Sunday |
| Route type | frequent · local · commuter · other |
| Part of trip | mid-route · last segment |
| Weather | snow (now or in the last 24 h) · heavy rain (≥ 2.5 mm in the hour) · light rain · dry |
| Silver Line | reported separately (low data coverage) |

---

## 9. Decision rules

1. **A target counts as met only if** the point estimate reaches it **and** the "not luck" check confirms the
   improvement.
2. **If T1 or T3 fail**, the platform keeps timetable (B0) or historical (B1 time) speeds as the default speed source,
   and the result is reported honestly. This matches slide 13 of the mid-semester presentation: "every model must beat
   a simple non-AI baseline on data it never saw – otherwise we report it and keep the baseline."
3. **The 10th–90th range is shown to users as uncertainty only if** its coverage on the validation period is within
   75–85%.
4. **Headline results are reported twice:** on all non-held-out routes, and again excluding the 5 sample routes
   examined during the proof of concept and Phase 1.2. This shows nothing was tuned on them.
5. **Routes 712 and 713** (new in 2025) are scored with the no-history model as an additional new-route test.

---

## 10. Reproducing the spec

```bash
python -m src.ai1.eval_spec        # rebuilds the spec; refuses to overwrite a frozen spec with different content
python -m pytest tests/test_ai1_eval_spec.py
```

The route summary it reads (`data/interim/ai1_phase2/routes_summary.parquet`) is built from the feature table:
rows per GTFS route in the training, validation and test periods, plus route type.
