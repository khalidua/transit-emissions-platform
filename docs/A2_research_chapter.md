# AI 2 Research Chapter: Can an Agency's Yearly Bus CO₂ Be Forecast?

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Pipeline:** AI 2 — Emissions outlook
**Author:** Omar Hazem
**Date:** 22 Dec 2026
**Phase reports this chapter is built from:**
- `docs/A2_phase4_0.md`, `docs/A2_phase4_1.md`: data and panel
- `docs/A2_phase5_0_success_criteria.md`: frozen rules
- `docs/A2_phase5_1.md`: baselines
- `docs/A2_phase5_2.md`: models
- `docs/A2_phase5_3_options.md`, `docs/A2_phase5_3_step1.md`, `docs/A2_phase5_3_step2.md`: reframed question

---

## Abstract

Transit planners want to know how their bus CO₂ will develop over the next few years. We tested whether a learned model
can forecast an agency's yearly tailpipe CO₂ better than simple rules, using 11 years (2015–2025) of fuel reported by
US agencies to the National Transit Database (NTD). The evaluation rules were frozen before any model was trained:
- rolling-origin backtests;
- separate practice and test years;
- a capped error measure (cMAPE);
- an agency bootstrap for significance;
- a minimum gain of 5% over the best simple method.

**Three findings:**
1. **Total CO₂ behaves almost like a random walk.** "Same as last year" had a 9.24% error one year ahead on the test
   years. The best of 64 model configurations reached 9.15% (−1.1%, not significant), and was 16% worse at two years.
2. **Given the planned service, CO₂ per mile is only slightly predictable.** When next year's revenue miles are given,
   a model beats the best simple method by 2% at one year and 4.4% at two years on the practice years. Both gains are
   statistically real, but below the 5% bar fixed in advance.
3. **Information on aging fleets did not help.** The share of buses near the end of their useful life added nothing.

Following the stop rule written before these results, no AI 2 model is deployed. The platform shows a labelled
simple projection instead. The study's contribution is the evaluation design and an honest negative result.

---

## 1. Introduction

### 1.1 Motivation
gtfs2emis, the emissions engine of the platform, estimates the emissions of one timetable at one point in time. It
cannot say how an agency's emissions will develop. A forecast of yearly bus CO₂, with a range, would let a planner see
the expected path before comparing fleet scenarios.

### 1.2 Research questions
- **RQ1.** Can a model trained on many agencies forecast an agency's **total** yearly bus CO₂, 1–3 years ahead, better
  than simple rules?
- **RQ2.** If the agency's **planned revenue miles** are given, can a model forecast **CO₂ per mile** better than
  simple rules?
- **RQ3.** Does information on **aging fleets** (buses near the end of their useful life) improve the forecast of RQ2?

### 1.3 Why a strict design was needed
Yearly series of a single agency are short, and a model chosen from many tries can look good by chance. Every rule was
therefore written down and locked before modelling (Section 3.6). Test years were scored only once, and any
continuation had to pass a stop rule fixed in advance.

---

## 2. Data

### 2.1 Sources
All data are public NTD tables, downloaded once and never edited.

| Table | Years | Use |
|---|---|---|
| Fuel and Energy | 2015–2025, one schema | Fuel burned per agency, mode and type of service → CO₂ (the target) |
| Revenue Vehicle Inventory | 2015–2025 | Fleet age, size, length and fuel mix |
| TS2.1 Service Data | 1991–2025 | Vehicle revenue miles (VRM), hours, peak vehicles, trips |

Only **Full Reporters** report fuel (about 415–430 bus agencies a year), but they run **90–91% of all US bus revenue
miles**.

### 2.2 The target: tailpipe CO₂
For each agency and year, bus modes MB and RB are combined, both directly operated and contracted. The target is
reported fuel × EPA emission factors (April 2022):

| Fuel | Factor |
|---|---|
| Diesel, "other fuel" (mostly renewable diesel) | 10.21 kg/gal |
| Biodiesel | 9.45 kg/gal |
| Gasoline | 8.78 kg/gal |
| LPG | 5.68 kg/gal |
| CNG | 6.73 kg per gasoline gallon equivalent |
| Electricity, hydrogen | 0 (tailpipe) |

Biodiesel and "other fuel" are included because agencies move the same gallons between these columns from year to
year. CO₂ per mile ("intensity") is CO₂ divided by revenue miles from TS2.1.

### 2.3 The panel
One row per agency per year, with cleaning flags rather than silent repairs:

| | Count |
|---|---|
| Agency-years | 4,605 (478 agencies) |
| **Usable agency-years** | **4,385 from 456 agencies** (99.4% of the CO₂) |
| Agencies with all 11 years usable | 333 |

Cleaning caught several kinds of problems:
- **unit typos** (for example, one large agency reported about 16 thousand instead of 16 million gallons of diesel in 2015);
- **impossible values** of CO₂ per mile and sudden jumps;
- **mergers and reporting changes**: marked as series breaks, so that a forecast never spans one.

National bus CO₂ in the panel falls from 5.11 Mt (2015) to 4.14 Mt (2021, COVID) and rises to 4.49 Mt (2025).

![National bus fuel and CO₂](figures/ai2_03_national_bus_fuel.png)

---

## 3. Method

### 3.1 Rolling-origin backtest
A forecast is made at an origin year T for the target year T + h, using only data from years ≤ T. This is repeated for
many origins.

| Horizon | Practice targets (choose models) | Test targets (scored once) |
|---|---|---|
| 1 year | 2018–2022 | 2023–2025 |
| 2 years | 2019–2022 | 2023–2025 |
| 3 years | 2020–2022 | 2023–2025 |

COVID target years (2020–2021) appear only in practice and do not count for model choice.

### 3.2 Scored rows
An agency-year is scored only when:
- the origin and target years are both usable and in the same series segment (no gap, merger or reporting change);
- the agency has at least 3 usable years in the 5 years up to the origin;
- the target CO₂ is above zero.

Every method is scored on exactly the same rows: 1,129 at one year and 1,110 at two years in the test.

### 3.3 Error measure
The primary measure is **cMAPE**: the mean absolute percentage error, with each row's error capped at 100%.

The cap is needed because fleets that go electric approach zero tailpipe CO₂. In one case a fleet's CO₂ fell from
1,770 t to 9 t, which gives a 20,000% error for "same as last year". In the practice years, the top 1% of rows made
57% of the uncapped MAPE. Uncapped MAPE, median error, WAPE (weighted by size) and the error of the summed total are
also reported.

### 3.4 Significance
The gain of a model is cMAPE(model) / cMAPE(baseline) − 1. Its 95% interval comes from 1,000 bootstrap resamples of
**whole agencies**, because one agency's errors in different years are related. A target counts only if the point
estimate reaches it **and** the whole interval lies below zero.

### 3.5 Simple methods (baselines)

| Name | Forecast | Used for |
|---|---|---|
| N0 | Same CO₂ as the origin year | RQ1 |
| N1 | Straight-line CO₂ trend over the last 5 usable years | RQ1 |
| N2 | Trend of revenue miles × trend of CO₂ per mile | RQ1 |
| I0 | Same CO₂ per mile as the origin year | RQ2, RQ3 |
| I1 | Straight-line trend of CO₂ per mile | RQ2, RQ3 |
| I2 | I0 × the median yearly change of CO₂ per mile of all agencies in earlier years | RQ2, RQ3 |

For RQ2 and RQ3, every method multiplies its CO₂ per mile by the same target-year revenue miles. These stand in for
the planned miles.

### 3.6 Models
Every model forecasts a **change** from the origin year:

> forecast = value at T × exp(k × predicted log change)

With k = 0 the forecast equals the simple "same as last year". The damping factor k ∈ {0.25, 0.5, 0.75, 1} lets the
practice years shrink an unreliable change.

- **Learners:** ridge regression and LightGBM with an absolute-error objective.
- **Designs (RQ1):** direct (one model of the CO₂ change), or decomposed (change in miles + change in CO₂ per mile).
- **Inputs, all known at the origin year:**
  - recent changes in CO₂, miles, CO₂ per mile, hours, riders and buses;
  - the position relative to the agency's recent mean and peak;
  - fleet shares and their changes;
  - average age, fleet size and spare ratio;
  - COVID flags.
- **RQ3 adds** the share of active buses at or within 1–2 years of the end of their minimum useful life, and the
  average useful life left. The useful lives approximate FTA Circular 5010.1E: 12 years for large buses, 10 for
  30–34 ft, 7 for smaller buses, 5 for cutaways and 4 for vans.
- Models are refitted at every origin on all earlier pairs.

### 3.7 Pre-registration and stop rule
- **Spec 1.0** (RQ1) was frozen on 5 Dec 2026, with a SHA-256 fingerprint of its content and of the panel. The code
  refuses to run if either changes. The success target was at least 5% lower cMAPE than the best baseline (stretch
  10%), with the significance rule.
- **For RQ2 and RQ3**, the test years had already been seen in RQ1, so all work used the **practice years only**. The
  test years were never loaded. A stop rule was written first: continue only if the gain over the best simple method
  is at least 5% and significant.
- **Honest estimate.** Settings were chosen leaving one target year out: choose on the other practice years, then score
  the remaining one. Choosing and scoring on the same years would be optimistic.

---

## 4. Results

### 4.1 Simple methods (RQ1)
"Same as last year" (N0) is the best simple method at every horizon, on practice and test years.

| Horizon | N0 (test) | N1 (test) | N2 (test) | N0 vs N1 [95% interval] |
|---|---|---|---|---|
| 1 year | **9.24%** | 14.71% | 14.41% | −37% [−41, −33] |
| 2 years | **12.86%** | 22.27% | 21.30% | −42% [−46, −38] |
| 3 years | **15.83%** | 26.93% | 25.77% | −41% [−45, −37] |

The trend methods fail on the test because the 2020–2021 COVID dip sits inside their 5-year history. They predicted a
further fall of about 8% when CO₂ actually grew by 1–2%.

![Baselines on the test years](figures/ai2_05_baselines_test.png)

### 4.2 Learned models vs "same as last year" (RQ1, spec 1.0, test scored once)

| Horizon | N0 | Best model (chosen on practice) | Model vs N0 [95% interval] | Target −5% |
|---|---|---|---|---|
| 1 year | 9.24% | 9.15% | −1.1% [−2.3, +0.3] | ❌ |
| 2 years | 12.86% | 14.96% | +16.3% [+11.7, +21.4] | ❌ |
| 3 years | 15.83% | 16.85% | +6.4% [+2.7, +10.5] | ❌ |

- At one year, the model is slightly better on average, but worse for the typical agency (median error 6.07% vs
  5.94%) and for large agencies (WAPE 6.91% vs 6.40%).
- **The 80% ranges were too narrow.** Their practice coverage was 72% at one year and 70% at two years, against a
  required 75–85%.
- The only sizeable gain was for fleets going electric: −7.2% (64 rows). It was found after the test, so it is a
  hypothesis, not a result.

### 4.3 Why the models lose
1. **Few normal years.** Fuel data start in 2015, and a scored forecast needs 3 years of history. Before the test,
   that leaves two normal year-to-year transitions (2018 and 2019), the COVID collapse (2020–2021) and the rebound
   (2022).
2. **The practice gains came from the rebound.** At two years, almost all of the practice gain came from 2022 (15.37%
   → 14.16%). The test years contain no such recovery.
3. **The model extrapolated a decline that had stopped.** On the two-year test it forecast an average fall of about
   7%, when CO₂ actually rose by about 3%.
4. **Most year-to-year change has no signal in the data.** The typical agency's CO₂ changes by about 6% a year.
   Service decisions, bus deliveries, fuel switches and reporting corrections are not recorded in advance.

### 4.4 Reframing: CO₂ per mile given planned miles (RQ2, practice only)
The "same as last year" error splits as follows. This is a quick check on practice targets 2017–2019 and 2022, one
year ahead, on 1,566 consecutive usable pairs:

| Forecast | Error of "same as last year" |
|---|---|
| Total CO₂ | 8.5% |
| CO₂ per mile, miles known | 7.2% |
| Revenue miles | 5.3% |

Knowing the planned miles removes only part of the error. Most of it is in CO₂ per mile.

The models were then tested on CO₂ per mile:

| Horizon | Rows | I0 | I1 | I2 | Model (honest) | Model vs I2 [95% interval] | Stop rule |
|---|---|---|---|---|---|---|---|
| 1 year | 1,129 | 7.08% | 9.41% | 6.92% | 6.77% | −2.2% [−3.8, −0.6] | ❌ |
| 2 years | 732 | 10.00% | 14.49% | 9.32% | 8.82% | −5.4% [−7.5, −3.3] | ✅ |

The two-year pass rested on one setting (ridge, strength 1000), which was at the edge of the search.

### 4.5 Fleet-age information and a wider search (RQ3, practice only)
Both changes were fixed before scoring: fleet-age features, and a ridge strength from 100 to 10,000.

| Horizon | I2 | Model, base features | Model, + fleet age | Base features vs I2 [95% interval] | Stop rule |
|---|---|---|---|---|---|
| 1 year | 6.92% | 6.78% | 6.77% | −2.0% [−3.8, −0.2] | ❌ |
| 2 years | 9.32% | 8.91% | 8.93% | −4.4% [−7.0, −1.6] | ❌ |

- **Fleet-age information added nothing.** The best two-year error was 8.82% with and without it.
- **The wider search exposed the selection noise.** The best setting was still ridge with strength 1000, now in the
  middle of the range, but only 1 of 36 settings reached −5% at two years, and 0 of 36 at one year. With more settings
  to choose from, the honest estimate fell from −5.4% to −4.4%.
- **The stop rule therefore failed,** and AI 2 model development stopped.

---

## 5. Discussion

### 5.1 Yearly agency bus CO₂ is close to a random walk
Across all designs, the best model gained at most a few percent over "same as last year". Next year's value is mostly
this year's value plus a change that the past does not reveal. This matches a common experience with short yearly
business and energy series: persistence is hard to beat.

### 5.2 Changing the question helped more than changing the model
Asking for CO₂ per mile with the planned service gave the only real gains (−2% at one year, −4.4% at two years). It
also turned a two-year model that was 16% worse than the simple method into one that is 4% better. Even so, the gains
are small and fragile, and depend on the chosen setting.

### 5.3 The design is the contribution
The study shows how such a forecast should be evaluated:
- rules frozen and fingerprinted before modelling;
- test years scored once;
- a capped error measure that survives fleets going electric;
- an agency bootstrap;
- honest leave-one-year-out estimates;
- a stop rule written before the results.

Each step prevented a false positive:
- On practice, the best of 64 RQ1 configurations looked 5% better at two years. On the test it was 16% worse.
- The RQ2 two-year pass (−5.4%) did not survive a wider search that had been fixed in advance.

### 5.4 What it means for the platform
- No AI 2 model is deployed, and no model-based range is shown.
- The outlook is a **labelled simple projection**: last year's CO₂ per mile × the usual yearly drift (I2) × the
  planned revenue miles. It needs no model, it is easy to explain, and on practice it beats "same as last year" by
  2% at one year and 7% at two years.
- Fleet changes are handled by the platform's gtfs2emis scenarios, not by a forecast.

---

## 6. Limits

1. **Short record.** Only about two normal year-to-year transitions exist before the test years, because fuel data
   start in 2015.
2. **COVID** breaks the middle of the record and dominates both the practice gains and the trend failures.
3. **The test years have been seen.** RQ2 and RQ3 used practice years only, so they have not been tested on unseen
   data.
4. **Planned miles were assumed to be exact** in RQ2 and RQ3. Real plans differ from the miles run, which adds the
   same error to every method.
5. **Only fuel-reporting agencies** (Full Reporters) are covered. Small and rural agencies are not.
6. **The fleet-age features approximate** FTA useful-life categories from vehicle type and length. They do not use
   mileage or rebuild dates.
7. **The CNG unit** (gasoline vs diesel gallon equivalent) is not stated by NTD. It changes national CO₂ by about
   3.6% but does not affect the comparison of methods.

---

## 7. Conclusion and future work

Under rules fixed in advance, a learned model does not forecast an agency's total yearly bus CO₂ better than "same as
last year" (RQ1). With planned service given, CO₂ per mile is slightly predictable (RQ2), but the gain stays below the
5% bar, and fleet-age information does not raise it (RQ3). The platform therefore shows a labelled simple
projection, and AI 2 is reported as research.

**Future work:**
1. **One clean test on new data.** When the NTD releases report year 2026, score the frozen best CO₂-per-mile model
   once, with no retuning. That is the only test on data that did not exist during development.
2. **Fleets going electric.** These are the agencies where "same as last year" is weakest. A model only for them
   should be pre-registered and tested on the next release.
3. **Forward-looking information.** Funded bus purchases, such as the FTA Low or No Emission Vehicle Program award
   lists, tell in advance which fleets will change. Matching them to NTD agencies could add the signal the past
   cannot.

---

## Reproduce

```bash
python -m src.ntd.io                 # Phase 4.0: NTD tables → data/interim/ntd/
python -m src.ntd.panel              # Phase 4.1: agency-year panel
python -m src.ai2.eval_spec          # Phase 5.0: frozen spec (refuses to overwrite)
python -m src.ai2.baselines          # Phase 5.1: baselines
python -m src.ai2.models             # Phase 5.2: models vs N0 (spec 1.0)
python -m src.ai2.step1_intensity    # Phase 5.3 step 1: CO₂ per mile (practice only)
python -m src.ai2.step2_fleet_age    # Phase 5.3 step 2: fleet age + wider search (practice only)
python -m pytest tests/
```
