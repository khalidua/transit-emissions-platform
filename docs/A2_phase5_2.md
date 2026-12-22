# AI Pipeline 2 — Phase 5.2: Can a learned model beat "same as last year"?

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Pipeline:** AI 2 — Emissions outlook (agency-year bus CO₂, 1–3 years ahead)
**Phase:** 5.2 — Models against the frozen baselines
**Author:** Omar Hazem
**Date:** 21 Dec 2026
**Code:** `src/ai2/models.py` (`python -m src.ai2.models`, about 20 s). It uses the frozen spec `src/ai2/eval_spec.json`
(Phase 5.0, SHA `7dc20f80…`) and the shared backtest `src/ai2/backtest.py`.
**Outputs:** `data/interim/ai2_phase5_2/`:
- practice_grid
- forecasts
- scores
- by_year
- by_group
- mbta
- summary

---

## 1. Short answer

**No. Under the rules frozen on 5 Dec 2026, no learned model beats "same as last year" (N0).**

| Horizon | N0 error (cMAPE), test 2023–2025 | AI 2 (chosen on practice) | AI 2 vs N0 [95% CI] | Target | Met? |
|---|---|---|---|---|---|
| **1 year** | 9.24% | 9.15% | −1.1% [−2.3%, +0.3%] | −5% (T1) | **No.** The gain is small and not significant. |
| **2 years** | 12.86% | 14.96% | **+16.3%** [+11.7%, +21.4%] | −5% (T2) | **No.** The model is clearly worse. |
| 3 years | 15.83% | 16.85% | +6.4% [+2.7%, +10.5%] | beat N0 and N1 (T4) | **No** |

The intervals come from resampling whole agencies (1,000 times), as the spec requires. A target counts only if the
improvement reaches the threshold **and** its whole interval lies below zero.

The spec already says what happens next: *"If T1 fails, the platform shows the best baseline as the 1–2 year outlook,
labelled as a simple projection, and the result is reported honestly."* This is also what Aaron's round 2 review
recommends: keep AI 2 out of the MVP and report it as a research chapter.

---

## 2. What was tested

### 2.1 Models
Every model forecasts a **change** from the origin year:

> forecast = CO₂(T) × exp(k × predicted log change)

With k = 0 the forecast is exactly N0. The model therefore only has to learn *when this year will differ from last
year*, and the damping factor k lets the practice windows shrink an unreliable change towards N0.

| Choice | Options (16 model settings × 4 damping factors = 64 configurations per horizon) |
|---|---|
| Design | **direct**: one model of the CO₂ change. **decomp** (SRS M-10 / M-11): change in revenue miles + change in CO₂ per mile. |
| Learner | **ridge** regression (strength 1, 10, 100, 1000), or **LightGBM** with an absolute-error objective (4 or 8 leaves, 100 or 300 trees) |
| Damping k | 0.25, 0.5, 0.75, 1 |

**Inputs.** Everything is known at the origin year, using only the agency's own series segment (no gap, merger or
reporting change):
- last-year and two-year changes in CO₂, miles, CO₂ per mile, hours, riders and buses
- where CO₂ and miles sit relative to the agency's recent mean and peak (to catch recovery)
- fleet shares (battery-electric, hybrid, CNG, diesel, gasoline, new buses) and their one-year changes
- average age, fleet size and spare ratio
- the number of history years, and COVID flags for the origin and target years

### 2.2 Rules (from the frozen spec)
- **Rolling origin.** A forecast made at origin T uses only data up to T. The model is refitted at every origin on all
  pairs (o, o + h) with o + h ≤ T.
- **Scored rows.** Exactly the baseline rows (`bt.eligible()`): 1,129 at one year, 1,110 at two years and 1,091 at
  three years in the test windows.
- **Selection.** For each horizon, the configuration was chosen on the **practice windows, non-COVID targets only**:
  2018, 2019 and 2022 at one year; 2019 and 2022 at two years.
- **Test.** Targets 2023–2025 were scored **once**, after the choice. Nothing was changed after seeing the test
  results.

### 2.3 What practice chose

| Horizon | Chosen configuration | Practice cMAPE | Practice N0 | Practice gain |
|---|---|---|---|---|
| 1 year | LightGBM, decomp, 8 leaves, 100 trees, k = 0.75 | 8.34% | 8.54% | −2.4% |
| 2 years | Ridge, direct, strength 1000, k = 1 | 12.02% | 12.66% | −5.1% |
| 3 years | LightGBM, decomp, 4 leaves, 100 trees, k = 1 | 24.47% | 25.50% | −4.0% |

Even on practice, the best of 64 configurations beat N0 by only 2.4% at one year. That was already a warning sign.

---

## 3. Test results (targets 2023–2025)

### 3.1 All measures

| Horizon | Method | cMAPE | MAPE | Median APE | WAPE | Total error |
|---|---|---|---|---|---|---|
| 1 year | **N0** | 9.24% | 10.04% | **5.94%** | **6.40%** | **−2.3%** |
| | AI 2 | **9.15%** | **9.94%** | 6.07% | 6.91% | −3.5% |
| 2 years | **N0** | **12.86%** | **13.75%** | **8.63%** | **10.11%** | **−4.4%** |
| | AI 2 | 14.96% | 15.68% | 12.40% | 15.08% | −12.9% |

At one year, AI 2 is slightly better on the average error but worse for the typical agency (median) and for large
agencies (WAPE). Its national total is also further off (T6 fails).

### 3.2 Best of each learner family (each chosen on practice)

| Horizon | Ridge vs N0 [95% CI] | LightGBM vs N0 [95% CI] |
|---|---|---|
| 1 year | −1.2% [−2.8%, +0.3%] | −1.1% [−2.3%, +0.3%] |
| 2 years | +16.3% [+11.7%, +21.4%] | +6.5% [+3.5%, +9.7%] |

Neither family passes.

### 3.3 By group (one year, test)

| Group | Rows | N0 | AI 2 | Change |
|---|---|---|---|---|
| 10–50 buses | 549 | 9.56% | 9.44% | −1.3% |
| 51–250 buses | 426 | 9.86% | 9.66% | −2.0% |
| >250 buses | 154 | 6.41% | 6.70% | +4.5% |
| Diesel | 649 | 8.02% | 8.03% | 0% |
| CNG | 259 | 9.54% | 9.49% | −0.5% |
| Mixed | 95 | 9.46% | 9.21% | −2.6% |
| Gasoline | 62 | 13.84% | 13.70% | −1.0% |
| **Electric** | 64 | 15.66% | 14.54% | **−7.2%** |

The only sizeable gain is for **fleets going electric** (ridge: 13.98%, −10.7%). These are the agencies where
"same as last year" is weakest. But this is only 64 rows from a few dozen agencies, and the group was looked at
**after** the test, so it is a hypothesis for a future test, not a result.

### 3.4 80% ranges (T3)
The range is built from earlier out-of-sample errors.

| | Practice coverage (non-COVID) | Test coverage |
|---|---|---|
| 1 year | 72.0% | 77.7% |
| 2 years | 70.1% | 68.6% |

The spec allows ranges to be shown only if their **practice** coverage is 75–85%, so **T3 fails**. The one-year test
coverage (77.7%) happens to fall inside the band.

### 3.5 MBTA (NTD 10003), one year ahead

| Target | Actual | N0 | AI 2 | AI 2 80% range |
|---|---|---|---|---|
| 2023 | 63,586 t | 60,029 t | 58,184 t | 51,979 – 66,147 t |
| 2024 | 62,543 t | 63,586 t | 62,330 t | 55,700 – 71,431 t |
| 2025 | 57,880 t | 62,543 t | 62,504 t | 55,911 – 71,925 t |

---

## 4. Why the model loses

### 4.1 There are very few "normal" years to learn from
- Fuel-based CO₂ exists from **2015**.
- A scored forecast needs 3 years of history, so the first origin is **2017**.
- After that:
  - 2018 and 2019 are normal years
  - **2020–2021 are the COVID collapse**
  - **2022 is the rebound**
  - 2023–2025 are the test

A model has about two normal year-to-year transitions to learn from before it is tested.

### 4.2 The practice gains came from the rebound year

| Target year (practice, non-COVID) | One year: N0 → AI 2 | Two years: N0 → AI 2 |
|---|---|---|
| 2018 | 7.12% → 6.97% | — |
| 2019 | 7.45% → 7.20% | 9.92% → 9.86% |
| 2022 (rebound) | 11.08% → 10.86% | **15.37% → 14.16%** |

At two years, almost all of the practice gain came from 2022. Forecasting the recovery from a 2020–2021 low is
learnable. 2023–2025 contain no such recovery, so that skill did not carry over.

### 4.3 The model learned a decline that stopped
On the two-year test, the model forecast an average **fall** in CO₂ of about 7.4% (mean log change −7.7%). Agencies
actually **rose** by about 3.2% (+3.1%). Training data up to the test origins covers years in which bus CO₂ was
falling, through 2015–2019 efficiency gains and then COVID. Service grew again after 2022, and a model fitted on the
past extrapolated the wrong direction. The trend baselines N1 and N2 fail for the same reason (Phase 5.1, section 4).

### 4.4 Most of an agency's year-to-year change is not predictable from NTD data
The typical agency's CO₂ changes by about 6% a year (N0's median error, 5.94%). Most of that comes from causes the
NTD does not record in advance:
- service changes decided during the year
- bus deliveries and retirements
- fuel switches
- reporting corrections

The inputs mostly describe the **past**, and the past says little about next year's change beyond "about the same".

---

## 5. What this means for the project

1. **Product.** Follow the spec's failure rule:
   - The optional outlook page shows the reported history and N0, labelled *"simple projection: same as last
     year"*.
   - No AI 2 forecast and no 80% range are shown.
   - The AgencyOutlook entity can stay out of the MVP schema (Aaron, round 2).
2. **Research chapter.** The result is a valid, reportable finding:
   - With a leakage-free rolling backtest and pre-registered criteria, **annual agency bus CO₂ is close to a random
     walk at 1–3 years**.
   - Persistence is very hard to beat: its error is 36–42% lower than the trend models' error.
   - The COVID break and the short fuel record are the main obstacles.

   Aaron explicitly called the backtest design and cMAPE "good" and asked for them to be reported as research.
3. **DSAI requirement.** AI 1 now has measured wins (`docs/A1_phase2_1_can_ai1_beat_the_median.md`), and AI 2 does
   not. Ask Dr. Ghalwash whether AI 1 plus an AI 2 research chapter with a negative result satisfies the requirement.

### 5.1 What must not happen now
Do **not** change AI 2 and score the 2023–2025 test again. After seeing these results, any new idea, such as dropping
COVID years from training or a special model for electric fleets, would be tuned to the test. It would no longer be a
fair test.

The honest way forward for any new idea is:
1. Write a **spec version 2.0**, frozen before running, with the new candidates, for example:
   - training without COVID-target pairs
   - a fleet-transition model for agencies with a battery-electric share of 20% or more
   - pooling horizons
2. Choose on the practice windows.
3. Test on **data the model has never seen**: the next NTD annual release, which adds target year 2026.

The 2023–2025 numbers above stay as the result for spec 1.0.

---

## 6. Reproduce

```bash
python -m src.ai2.models      # about 20 s
```

The run checks the spec fingerprint and the panel fingerprint (`load_spec`). Ridge regression is computed in closed
form with numpy, because scikit-learn is not installed. LightGBM uses its native API, with seed 20261205.
