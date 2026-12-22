# AI Pipeline 2 — Phase 5.3, Step 2: Fleet-Age Features and a Wider Search

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Pipeline:** AI 2 — Emissions outlook
**Author:** Omar Hazem
**Date:** 22 Dec 2026
**Builds on:** `docs/A2_phase5_3_step1.md` and `docs/A2_phase5_3_options.md`
**Code:** `src/ai2/step2_fleet_age.py` · **Outputs (local, gitignored):** `data/interim/ai2_step2/`

---

## 1. Short answer

**The step 1 pass does not hold.**

- **Fleet-age features add nothing:** 8.82% with or without them, at 2 years.
- **With the wider search fixed in advance, the honest 2-year gain falls from −5.4% to −4.4%** [−7.0, −1.6]. That is
  still real, but below the 5% stop-rule bar.
- At 1 year the gain stays about −2%.

| Horizon | Best simple method (I2) | Model (honest estimate) | Model vs I2 [95% interval] | Stop rule (≥5% and significant) |
|---|---|---|---|---|
| 1 year | 6.92% | 6.78% | −2.0% [−3.8, −0.2] | ❌ Fails |
| 2 years | 9.32% | 8.91% | −4.4% [−7.0, −1.6] | ❌ Fails, narrowly |

Practice years only. The test years 2023–2025 were not loaded.

**Following the stop rule written in advance:** stop developing AI 2 models, do not freeze spec v2.0, and report AI 2
as research. The platform shows the simple projection I2 × planned miles.

---

## 2. What step 2 tested

Step 1 passed at 2 years (−5.4%), but only with one setting (ridge, α = 1000), which was at the edge of its search.
Step 2 made two changes, both fixed before scoring:

1. **Fleet-age features**, from the NTD Revenue Vehicle Inventory. Buses near the end of their life are likely to be
   replaced soon by cleaner ones. For each agency and year, active-fleet weighted:
   - `share_due`: share of buses at or past their minimum useful life;
   - `share_due_1`, `share_due_2`: share within 1 or 2 years of it;
   - `life_left`: average years of useful life left.

   The useful life approximates FTA Circular 5010.1E:

   | Vehicle | Years |
   |---|---|
   | Articulated, over-the-road and double-decker buses, and buses ≥ 35 ft | 12 |
   | Buses 30–34 ft | 10 |
   | Buses < 30 ft | 7 |
   | Cutaways | 5 |
   | Vans and cars | 4 |

   99.7% of origin rows have these features.

2. **A wider ridge search:** α = 100, 300, 1000, 3000 and 10,000, plus the same 4 LightGBM settings and damping
   k = 0.25–1. That is 36 settings per feature set.

Everything else is as in step 1:
- same scored rows (1,129 at 1 year, 732 at 2 years, non-COVID targets);
- same baselines: I0 (last year), I1 (trend), I2 (last year × median drift);
- same honest estimate: choose the setting on the other target years, then score the remaining one.

---

## 3. Results

### 3.1 Scores (honest estimate)

| Horizon | Method | cMAPE | Median % error | WAPE | Error of the summed total |
|---|---|---|---|---|---|
| 1 year | I0 | 7.08% | 4.00% | 5.15% | +1.7% |
| 1 year | I1 | 9.41% | 5.46% | 6.33% | −1.2% |
| 1 year | **I2** | **6.92%** | 3.89% | 5.07% | +0.5% |
| 1 year | Model, step 1 features | 6.78% | 4.00% | 4.98% | −0.0% |
| 1 year | Model, + fleet age | 6.77% | 3.77% | 4.98% | +0.2% |
| 2 years | I0 | 10.00% | 5.86% | 7.49% | +4.1% |
| 2 years | I1 | 14.49% | 8.41% | 9.84% | −1.4% |
| 2 years | **I2** | **9.32%** | 5.19% | 6.65% | +1.6% |
| 2 years | Model, step 1 features | 8.91% | 5.19% | 6.51% | −0.1% |
| 2 years | Model, + fleet age | 8.93% | 5.31% | 6.53% | +0.1% |

### 3.2 Model vs the best simple method (I2), honest estimate

| Horizon | Step 1 features | + fleet age | Either set |
|---|---|---|---|
| 1 year | −2.0% [−3.8, −0.2] | −2.2% [−3.7, −0.5] | −1.8% [−3.7, +0.0] |
| 2 years | **−4.4%** [−7.0, −1.6] | −4.1% [−6.9, −1.4] | −4.2% [−6.8, −1.4] |

### 3.3 Best error per ridge setting (all practice targets pooled)

| Horizon | α = 100 | 300 | 1000 | 3000 | 10,000 |
|---|---|---|---|---|---|
| 1 year | 6.76% | 6.72% | **6.71%** | 6.74% | 6.83% |
| 2 years | 9.02% | 8.87% | **8.82%** | 8.93% | 9.09% |

- α = 1000 is now in the middle of the search, and it is still the best. So the step 1 result was not an edge effect.
- But only **1 of 36 settings** reaches −5% at 2 years, and **0 of 36** at 1 year. Most settings gain 2–5%.
- With more settings to choose from, the honest estimate picks α = 300 for one target year, chosen on the other year
  only, and the gain drops to −4.4%. This is the selection noise that the honest estimate is designed to show.

---

## 4. What it means

1. **CO₂ per mile, given planned miles, is a little predictable.** A model gains a real 2% at 1 year and 4% at 2 years
   over the best simple method. Every interval except one lies below zero.
2. **The gain is too small and too fragile for the stop rule.** It depends on the setting, it rests on 2 target years
   at 2 years, and fleet-age information does not add to it.
3. **The simple method I2 is a good product feature.** "Last year's CO₂ per mile × the usual yearly drift × the planned
   miles" beats "same as last year" by 2% at 1 year and 7% at 2 years. It needs no model and is easy to explain.
4. **The stop rule was written before the results**, in `docs/A2_phase5_3_options.md`. Lowering the bar from 5% to 4%
   now, after seeing −4.4%, would be moving the goalposts.

---

## 5. Recommendation

1. **Stop developing AI 2 forecasting models.** Do not freeze spec v2.0 for a model.
2. **In the platform,** show the 1–2 year outlook as **I2 × planned miles**, labelled as a simple projection.
3. **The AI 2 research chapter** reports:
   - Phase 5.2: no model beats "same as last year" for total CO₂;
   - Phase 5.3: with planned miles, CO₂ per mile is slightly predictable (−2% to −4%), but below the bar;
   - fleet-age information does not help;
   - the design: pre-registered rules, honest leave-one-year-out estimates and a stop rule.
4. **Optional, later:** the next NTD release (target year 2026) could test the ridge α = 1000 model once, without any
   new tuning, as a small after-the-project check.

---

## 6. Limits

1. Only 2 target years at 2 years (2019, 2022) and 3 at 1 year (2018, 2019, 2022).
2. Planned miles are assumed to be exact. Noisy miles would add the same error to every method; the ranking would not
   change, but all errors would grow.
3. The useful-life table approximates FTA's categories from the vehicle type and length. It does not use mileage or
   rebuild dates.
