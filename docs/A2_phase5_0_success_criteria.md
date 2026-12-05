# AI Pipeline 2 — Phase 5.0 Report: Success Criteria (Frozen Before Modelling)

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Pipeline:** AI 2 — Emissions outlook (agency-year bus CO₂ forecast, 1–2 years ahead)
**Phase:** 5.0 — Success criteria
**Author:** Omar Hazem
**Date:** 5 Dec 2026
**Code:** `src/ai2/backtest.py` (scored rows, baselines, metrics), `src/ai2/eval_spec.py` → `src/ai2/eval_spec.json`;
tests in `tests/test_ai2_eval_spec.py`
**Input:** the Phase 4.1 panel (`docs/A2_phase4_1.md`)

---

## 1. Summary

Before any AI 2 model is trained, the rules it will be judged by are written down and locked. This is the same
"pre-registration" as AI 1's Phase 2.0: nobody can move the goalposts after seeing the results.

**The main target:** forecasting each agency's bus CO₂ **one year ahead**, the model must make an average % error at
least **5% lower** (stretch **10% lower**) than the best simple baseline. The test years are 2023, 2024 and 2025, and
the gain must survive a statistical check.

The targets were set from the **practice years only** (target years 2018–2022), without looking at the test years.
Two findings changed the plan's first proposal (a 10% minimum on plain MAPE):

1. **"Same as last year" (N0) is a very strong baseline.** It wins in every year and at every horizon, with an
   average error of 8.5% at one year. Even a perfect choice of the best baseline for each agency would be only 18%
   better than N0. A 10% minimum would ask the model to capture more than half of that maximum, so 10% becomes the
   stretch target and 5% the minimum.
2. **The plain average % error (MAPE) breaks when a fleet goes electric.** As an agency's CO₂ approaches zero, the
   % error explodes. Antelope Valley's CO₂ fell from 1,770 t to 9 t, so N0 was off by 20,000% on that one row. In the
   practice years, the top 1% of rows made 57% of the total MAPE. The primary metric is therefore **cMAPE**: each
   row's % error is **capped at 100%**. Plain MAPE is still reported.

The spec is saved as `src/ai2/eval_spec.json` with a SHA-256 fingerprint. The later code refuses to run if the file
was edited, or if the panel is not the one the spec was frozen on.

---

## 2. Words used

| Term | Meaning |
|---|---|
| **Origin (T)** | The year the forecast is made. The forecast may use only data from years ≤ T. |
| **Horizon (h)** | How far ahead: target year = T + h. |
| **Backtest** | Pretend it is year T, forecast T + h, compare with what really happened. Repeated for many T ("rolling"). |
| **Practice windows** | Backtests with target years ≤ 2022: used to choose the model and its settings. |
| **Test windows** | Backtests with target years 2023–2025: scored once at the end with the frozen model. |
| **APE** | Absolute % error of one forecast: \|forecast − actual\| / actual. |
| **cMAPE** | Average APE with each row capped at 100% (primary metric). |
| **MAPE** | Average APE without the cap (the SRS wording; reported). |
| **WAPE** | Total absolute error / total actual CO₂: counts large agencies more. |
| **80% range** | The model's low (10th percentile) and high (90th percentile) forecast. 80% of actual values should fall inside. |
| **Bootstrap** | Re-draw the agencies at random 1,000 times to see whether a gain is real or luck. |

---

## 3. What is scored

### 3.1 Windows

| Horizon | Practice origins (targets) | Test origins (targets) |
|---|---|---|
| 1 year | 2017–2021 (2018–2022) | 2022–2024 (2023–2025) |
| 2 years | 2017–2020 (2019–2022) | 2021–2023 (2023–2025) |
| 3 years | 2017–2019 (2020–2022) | 2020–2022 (2023–2025) |

- COVID target years (2020–2021) appear only in practice windows. They are reported with a flag and do not count for
  choosing the model.
- In the test, the chosen configuration is refitted at each origin on all years ≤ T. Practice never sees a test year
  (checked by a test).

### 3.2 Which agency-years count

A forecast for an agency counts when:
- the origin year and the target year are both **usable** (Phase 4.1 cleaning);
- they are in the **same series segment**, so there is no missing year, merger or reporting change between them;
- the agency has **at least 3 usable years** in the 5 years up to the origin;
- the target CO₂ is above 0. A fully electric fleet has no tailpipe CO₂, so a % error is undefined; such fleets are
  described separately.

Every method (baselines and models) is scored on exactly the same rows.

| Horizon | Practice rows (agencies) | Test rows (agencies) |
|---|---|---|
| 1 year | 1,884 (407) | 1,129 (385) |
| 2 years | 1,481 (389) | 1,110 (379) |
| 3 years | 1,100 (386) | 1,091 (373) |

Test rows at 1 year by group:
- **Size** (active buses at the origin): 549 with 10–50, 426 with 51–250, 154 with more than 250.
- **Fuel mix** (from reported fuel at the origin): 649 diesel, 259 CNG, 95 mixed, 64 electric (≥ 20% battery-electric
  buses), 62 gasoline.

### 3.3 Baselines

| Name | Forecast |
|---|---|
| **N0** | Same as the origin year |
| **N1** | Straight line through the agency's CO₂ over the usable years T−4…T, extended to T + h |
| **N2** | Straight line of revenue miles × straight line of CO₂ per revenue mile (same years) |

Straight lines are not allowed below 0. The **best baseline** is the one with the lowest cMAPE on the test rows.

### 3.4 Baselines on the practice years (the evidence behind the targets)

cMAPE, COVID target years left out:

| Horizon | Rows | N0 | N1 | N2 | Perfect pick per row* |
|---|---|---|---|---|---|
| 1 year (targets 2018, 2019, 2022) | 1,129 | **8.5%** | 11.4% | 11.2% | 7.0% (−18%) |
| 2 years (targets 2019, 2022) | 732 | **12.7%** | 17.1% | 17.0% | 10.2% (−19%) |
| 3 years (target 2022) | 368 | **25.5%** | 29.7% | 28.8% | 21.1% (−17%) |

\*An impossible "oracle" that knows the answer and picks whichever of N0, N1, N2 is closest for each row. It shows
how much room there is between the baselines. A real model can, in principle, beat it, because it also sees fleet
age and fuel mix.

1-year cMAPE by practice target year (N0 / N1 / N2):

| 2018 | 2019 | 2020 (COVID) | 2021 (COVID) | 2022 |
|---|---|---|---|---|
| 7.1 / 9.7 / 9.6% | 7.4 / 9.6 / 9.7% | 18.2 / 20.1 / 19.8% | 14.0 / 17.3 / 17.0% | 11.1 / 14.8 / 14.4% |

N0 is best in every year. Smaller agencies are harder to forecast: N0 makes 9.4% errors for 10–50 buses against 6.4%
for more than 250 buses.

---

## 4. Metrics

| Metric | Use |
|---|---|
| **cMAPE** | **Primary**; capped at 100% per row |
| MAPE (uncapped) | Reported (SRS wording) |
| Median APE | Reported: the typical agency |
| WAPE | Reported: weighted by size |
| MAE (t CO₂) | Reported |
| Total error | Sum of forecasts vs sum of actual CO₂: a national-total check |
| 80% range coverage | Share of rows inside the 10th–90th percentile forecast |
| Improvement | cMAPE(model) / cMAPE(baseline) − 1; negative = better |
| Significance | Bootstrap over agencies (an agency's rows move together); the 95% interval of the improvement must be entirely below 0 |

---

## 5. Targets

| # | What | Minimum | Stretch |
|---|---|---|---|
| **T1 (primary)** | 1-year cMAPE vs the best baseline, test years 2023–2025 | **−5%** | **−10%** |
| T2 | 2-year cMAPE vs the best baseline | −5% | −10% |
| T3 | Coverage of the 1-year 80% range (2-year also reported) | 75–85% | 78–82% |
| T4 | 3-year forecast | Shown in the platform only if it beats N0 and N1 | — |
| T5 | Errors by size class and fuel mix (1 year) | Reported; no size class worse than N0 without explanation | Beats N0 in every group with ≥ 30 rows |
| T6 | Total error (1 year) | Reported | No larger than N0's |

Status: **proposed; to be agreed with the supervisor**, as for AI 1.

## 6. Decision rules

1. A target is met only if the point estimate reaches it **and** the bootstrap shows the gain is real.
2. If T1 fails, the platform shows the best baseline as the 1–2 year outlook, labelled as a simple projection, and the
   result is reported honestly.
3. The 80% range is shown to users only if its coverage on the practice windows is 75–85%.
4. All metrics and groups are reported, also when targets are missed.
5. If the panel changes (different fingerprint), the spec is not edited. A new version is written and the reason
   documented.

---

## 7. Changes needed in the SRS draft

The SRS (Milestone 5, section 8 "Evaluation Plan") still has the plan's first proposal. These lines should change:

| Where | Now | Change to |
|---|---|---|
| Evaluation table, row "Primary (AI 2, RQ2)", metric | 1-year-ahead MAPE of yearly bus CO₂ | 1-year-ahead **cMAPE** (MAPE with each agency-year's error capped at 100%) of yearly bus CO₂ |
| Same row, minimum / stretch | ≥ 10% lower than the best of N0, N1, N2 / ≥ 20% lower | **≥ 5% lower** than the best of N0, N1, N2 / **≥ 10% lower** |
| Row "Secondary (AI 2)", stretch | 2-year MAPE beats N0 and N1 | 2-year cMAPE ≥ 5% lower than the best baseline (≥ 10% stretch) |
| Data challenges text | "scale-free MAPE" | "scale-free MAPE (capped at 100% per agency-year, because fleets going electric approach zero CO₂)" |
| Final evaluation text | "MAPE and MAE on CO₂" | "cMAPE, MAPE and MAE on CO₂" |

---

## 8. Next: Phase 5.1, baselines

Run N0, N1 and N2 on the **test** windows through the frozen spec (`load_spec`). This gives the numbers the model has
to beat, by horizon, year, size and fuel mix, plus the MBTA example. The model work (Phase 5.2–5.3) then uses the
practice windows only to choose its settings.
