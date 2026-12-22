# AI Pipeline 2 — Phase 5.3, Step 1: Is CO₂ per Mile Predictable?

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Pipeline:** AI 2 — Emissions outlook
**Author:** Omar Hazem
**Date:** 22 Dec 2026
**Builds on:** `docs/A2_phase5_2.md` (models vs "same as last year") and `docs/A2_phase5_3_options.md` (Option 1, step 1)
**Code:** `src/ai2/step1_intensity.py` · **Outputs (local, gitignored):** `data/interim/ai2_step1/`

---

## 1. Short answer

**Partly yes.** When the planned revenue miles are given, a model predicts CO₂ per mile better than the simple
methods:

| Horizon | Best simple method | Model | Model vs best simple method [95% interval] | Stop rule (≥5% and significant) |
|---|---|---|---|---|
| 1 year | 6.92% | **6.77%** | **−2.2%** [−3.8, −0.6] | ❌ Fails: real, but too small |
| 2 years | 9.32% | **8.82%** | **−5.4%** [−7.5, −3.3] | ✅ Passes |

Errors are cMAPE (mean % error, each row capped at 100%), on practice years only. The test years 2023–2025 were not
used.

**Decision:** continue Option 1 for the **2-year** horizon (step 2 of the options note). At 1 year, show the simple
projection.

---

## 2. Why this step was run

Phase 5.2 showed that no model beats "same as last year" (N0) for an agency's **total** yearly bus CO₂. The options note
proposed a different question:

> CO₂ = revenue miles × CO₂ per mile. The agency already knows its planned service (miles). AI 2 predicts only the
> CO₂ per mile, which depends on the fleet.

Before building anything, step 1 checks on the practice years whether CO₂ per mile is more predictable than its own
simple forecasts. The stop rule was written in advance: continue only if the gain is at least 5% and its interval lies
below zero.

---

## 3. Set-up

| Item | Value |
|---|---|
| Data | Agency-year panel of Phase 4.1 (NTD), usable rows only |
| Windows | Practice windows of the frozen spec 1.0. Only years up to 2022 are loaded |
| Scored rows | The Phase 5.2 rows (`bt.eligible`) that also have target-year revenue miles; non-COVID targets only |
| 1 year | 1,129 rows; target years 2018, 2019 and 2022 |
| 2 years | 732 rows; target years 2019 and 2022 |
| Planned miles | The actual target-year revenue miles stand in for the planned miles, so the CO₂ error equals the error in CO₂ per mile |
| Models | Same features, learners and damping as Phase 5.2: ridge (α = 1, 10, 100, 1000) and LightGBM (4 or 8 leaves, 100 or 300 trees), damping k = 0.25–1. That is 32 settings per horizon. The model predicts the log change of CO₂ per mile from the origin year |
| Training | At each origin year T, refitted on all pairs whose target year is ≤ T |
| Significance | 95% bootstrap interval, resampling whole agencies |

**Simple methods (baselines):**

| Name | Forecast of CO₂ per mile |
|---|---|
| I0 | Same as the origin year |
| I1 | Straight-line trend over the last 5 years |
| I2 | I0 × the median yearly change of all agencies in earlier years (buses slowly get cleaner) |

I2 replaces the "fleet-age reference" of the options note. It is simpler and has no learned parameters.

**Two estimates of the model's gain:**
- **Optimistic:** the best of the 32 settings, scored on the same years it was chosen on.
- **Honest:** leave one target year out. The setting is chosen on the other target years, then scored on the remaining
  one. The stop rule uses this estimate.

---

## 4. Results

### 4.1 Main scores (honest estimate)

| Horizon | I0 | I1 | I2 | **Model** | vs I0 | vs I2 [95% interval] |
|---|---|---|---|---|---|---|
| 1 year | 7.08% | 9.41% | 6.92% | **6.77%** | −4.4% | **−2.2%** [−3.8, −0.6] |
| 2 years | 10.00% | 14.49% | 9.32% | **8.82%** | −11.8% | **−5.4%** [−7.5, −3.3] |

- The trend (I1) is the worst method at both horizons, as it was for total CO₂ in Phase 5.1.
- The median-drift method (I2) is the best simple method at both horizons.
- The optimistic estimate is close to the honest one: −3.0% at 1 year, and the same −5.4% at 2 years.

### 4.2 By target year (model vs I0, honest estimate)

| Horizon | 2018 | 2019 | 2022 |
|---|---|---|---|
| 1 year | −4.2% | −6.4% | −3.0% |
| 2 years | — | −10.5% | −12.8% |

The model beats I0 in every target year, including 2022, the year after COVID.

### 4.3 Other measures (honest estimate)

| Horizon | Method | Median % error | WAPE (weighted by size) | Error of the summed total |
|---|---|---|---|---|
| 1 year | I2 | 3.89% | 5.07% | +0.5% |
| 1 year | Model | 3.88% | 4.96% | −0.0% |
| 2 years | I2 | 5.19% | 6.65% | +1.6% |
| 2 years | Model | 5.19% | 6.49% | −0.4% |

The median error barely changes. The model's gain comes from fewer large errors, and its summed total is almost
unbiased.

### 4.4 Which settings were chosen

| Horizon | Chosen setting | Best ridge by α (cMAPE) | Best LightGBM |
|---|---|---|---|
| 1 year | Ridge, α = 1000, k = 0.75 (LightGBM, 8 leaves, chosen for 2022) | 6.90 / 6.80 / 6.76 / 6.71% | 6.73% |
| 2 years | Ridge, α = 1000, k = 1 (chosen in both folds) | 9.05 / 9.08 / 9.02 / 8.82% | 9.25% |

- At 2 years, **only ridge with α = 1000 reaches the 5% bar.** The other ridge settings gain 2.6–3.2% over I2.
  LightGBM is no better than I2.
- α = 1000 is the strongest smoothing tried, which sits at the edge of the grid. The model makes gentle corrections
  for all agencies rather than large corrections for a few.

---

## 5. What it means

1. **Changing the question works better than changing the model.** For total CO₂ at 2 years, Phase 5.2's model was
   16% worse than N0. For CO₂ per mile with planned miles, a model is 5.4% better than the best simple method.
2. **At 1 year, last year's CO₂ per mile is almost as good as anything.** The model's gain (2.2%) is real but too small
   to justify a learned model in the product.
3. **At 2 years, fleets change enough** (deliveries, retirements, aging) for a model to add value.
4. **For the product,** the planner enters the planned miles, and the platform shows: "expected bus CO₂ in two years
   under this service is about X t." It is the CO₂ that the fleet, not the service plan, will produce.

---

## 6. Limits

1. **The 2-year result rests on 2 target years** (2019 and 2022) and 732 rows. Leave-one-year-out with two years
   means each setting is chosen on a single year.
2. **The pass depends on one setting.** Only α = 1000 clears the 5% bar, and it is at the edge of the grid. A wider
   search, for example α up to 10,000, must be decided before step 2 is scored.
3. **Perfect planned miles are assumed.** Real plans differ from the miles actually run. A test with noisy miles is
   needed.
4. **These are practice years.** They were also used in Phase 5.2 for model choice. The result must be confirmed on
   data the model was never tuned on.
5. **No ranges yet.** The 80% range has not been checked for this target.

---

## 7. Next steps

Following the options note, the 2-year horizon passed step 1:

1. **Step 2:** add the fleet-age features (share of buses near the FTA minimum useful life). Fix the ridge grid,
   including larger α, and freeze **spec v2.0** before any new scoring: target, horizon, baselines (I0, I1, I2),
   scored rows and thresholds.
2. **Robustness:** a noisy-miles test, and the 80% range coverage.
3. **Fair test:** agencies held out from development, then the next NTD release (target year 2026).
4. **Keep the Phase 5.2 result** in the report as it is.
5. **At 1 year,** show I2 (last year × the usual drift) as a labelled simple projection.
