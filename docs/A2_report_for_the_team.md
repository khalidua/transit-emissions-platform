# AI 2 Report: What We Tested and What We Found

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Component:** AI 2, yearly bus CO₂ outlook
**Author:** Omar Hazem
**Date:** 26 Dec 2026

---

## 1. In short

- **Goal:** predict an agency's total bus CO₂ one to three years ahead.
- **Result:** no model qualified. "Same as last year" is as good one year ahead, and better two and three years ahead.
- **Main reason:** next year's CO₂ depends on decisions, such as service cuts and new buses, that are not in the data.
- **In the platform:** no AI 2 forecast. The optional outlook page shows the history and repeats the last value. The SRS and
  Milestone 6 already plan for this case, so the design does not change.
- **In our documents:** AI 2 becomes a research result. Section 2 lists the text to update.

---

## 2. What to change for Milestone 7

These places need an update if their text goes into the Milestone 7 report:

| Where | What it says now | Change to |
|---|---|---|
| SRS 6A, AI 2 rows of the targets table | Targets only | Add the results: no target was met (section 5) |
| SRS 6A, M-10 | "Ridge and lasso" | "Ridge". Lasso was not tested |
| SRS US-12 and FR-27, scenario lines | Needs a qualified forecast | Not available in this release, because no forecast qualified |
| Milestone 6, 4A.2 "Annual outlook" | "The team has yet to report a qualifying model score" | "No model qualified", with the scores from section 5 |
| Milestone 6, risk RK-04 "Model loses to baseline" | A possible risk | It happened for AI 2, and the planned response was used |
| Presentation slides | "AI 2 projects agency CO₂ 1–2 years ahead, with scenario lines" | "We tested a yearly forecast. No model beat 'same as last year'" |

**No change needed:** SRS US-11, FR-26 and use case UC-05. They already say that the page falls back to the history and the
last value.

**Text ready to use:**

> We tested whether machine learning can forecast an agency's yearly bus CO₂, using fuel reported by 456 US agencies from
> 2015 to 2025. The rules were fixed before training. One year ahead, the best model had an error of 9.15%, against 9.24%
> for "same as last year", a difference that could be due to chance. Two years ahead it was worse, 14.96% against 12.86%.
> No model qualified, so the platform shows the reported history and repeats the last value.

---

## 3. The data

**Source:** the US National Transit Database (NTD), 2015–2025. One row is one agency in one year.

| Table | What we used |
|---|---|
| Fuel and Energy | Gallons burned, by fuel type |
| Service Data | Miles, hours and riders |
| Vehicle Inventory | Bus age, fuel type and fleet size |

**What we did:**
1. **Calculated CO₂** as fuel × a fixed EPA factor. One gallon of diesel gives 10.21 kg.
2. **Removed bad rows:** impossible values, sudden one-year spikes and agencies with fewer than 10 buses. For example, Chicago
   reported about 16 thousand gallons of diesel in 2015 instead of about 16 million.
3. **Marked breaks**, so that no forecast crosses a merger or a missing year.

This left **4,385 usable rows from 456 agencies**. Agencies that report fuel run about 90% of US bus miles.

---

## 4. The models and the test

### 4.1 The models

The model predicts how much CO₂ will change from this year:

> forecast = this year's CO₂ × exp(k × predicted change)

`k` sets how much we trust the model. With `k = 0` the forecast is exactly "same as last year".

| Choice | Options |
|---|---|
| Ridge regression (linear) | Strength 1, 10, 100 or 1000 |
| LightGBM (decision trees) | 4 or 8 leaves, with 100 or 300 trees |
| Design | Predict CO₂ directly, or miles and CO₂ per mile separately |
| `k` | 0.25, 0.5, 0.75 or 1 |

This gives **64 configurations** for each horizon. Each uses 28 inputs, such as recent changes in CO₂ and miles, fuel mix,
bus age, fleet size and COVID flags.

### 4.2 The test

| Step | Rule |
|---|---|
| Choosing the configuration | Target years 2018, 2019 and 2022 |
| Final test, scored once | Target years 2023–2025 |
| Information allowed | Only years up to the year the forecast is made |
| Error measure | Average % error, with each agency-year capped at 100% (cMAPE) |
| To qualify | At least 5% less error than the best simple method, and not explained by chance |

The rules were fixed on 5 December 2026, before any model was trained. The cap is needed because a fleet that goes electric
gets close to zero CO₂, which makes its % error explode.

---

## 5. Results

**Average error on the test years (lower is better):**

| Years ahead | Same as last year | Straight-line trend | Best AI 2 model | AI 2 compared with "same as last year" |
|---|---|---|---|---|
| 1 | 9.24% | 14.71% | 9.15% | 1.1% better, could be chance |
| 2 | **12.86%** | 22.27% | 14.96% | 16% worse |
| 3 | **15.83%** | 26.93% | 16.85% | 6% worse |

**The configurations chosen:**

| Years ahead | Model |
|---|---|
| 1 | LightGBM, miles and CO₂ per mile, 8 leaves, 100 trees, k = 0.75 |
| 2 | Ridge, direct, strength 1000, k = 1 |
| 3 | LightGBM, miles and CO₂ per mile, 4 leaves, 100 trees, k = 1 |

**The targets:**

| Target | Needed | Result | Met? |
|---|---|---|---|
| One year ahead | 5% less error | 1.1% less | No |
| Two years ahead | 5% less error | 16% more | No |
| Real values inside the 80% range, practice years | 75–85% | 72% (one year), 70% (two years) | No |

**Example, Boston 2025:** the real value was 57,880 t. "Same as last year" gives 62,543 t and AI 2 gives 62,504 t. Neither saw
the fall coming.

---

## 6. Why it failed

1. **The cause of the change is not in the data.** Service cuts, bus deliveries and fuel switches are decided later. The data
   only describes the past.
2. **There are too few years.** We have many agencies but only 11 years, with COVID in the middle. Only 2018 and 2019 were
   normal target years before the test.
3. **The direction changed.** Two years ahead, the model predicted an average fall of about 7%. CO₂ rose by about 3%.
4. **The practice score was misleading.** Two years ahead, the model looked 5% better in practice. Almost all of that came from
   the 2022 recovery after COVID, which did not happen again.

The algorithm is unlikely to be the cause: a linear model and a tree model both failed.

---

## 7. What else we tried

| Attempt | Result | Decision |
|---|---|---|
| Predict **CO₂ per mile**, with the planned miles given (practice years only) | 2.0% better than the best simple method at one year, 4.4% at two years. We needed 5% | Stopped |
| Add **fleet age** | No improvement | Stopped |
| New idea: **fuel use per trip** (2 buses, one city) | 18–19% better than the agreed baseline, but a simple formula with the hour of day does equally well | Not recommended |
| New idea: **riders per route** (6 cities) | 4.7% better than a simple formula, could be chance. We needed 10% | Stopped |

**Can AI 2 be fixed?** Very unlikely with the same question and the same data. The best untested idea is to add information
about the future, such as funded bus purchases. A fair test would also need the 2026 data, because we have already seen the
2023–2025 results.

---

## 8. Decisions for the team

1. **Which simple projection should the outlook page show?**
   - **Repeat last year's CO₂.** This is already in the SRS and Milestone 6. *Recommended for Milestone 7.*
   - **Last year's CO₂ per mile × the usual yearly change × planned miles.** It had 2% less error at one year and 7% at two
     years than keeping CO₂ per mile unchanged. It was only checked on practice years, and the planner must enter the miles.
2. **Is AI 1 plus this research result enough for the AI part of the project?** Omar will ask Dr. Ghalwash. No replacement
   for AI 2 has been chosen.

---

## 9. Limits to state openly

1. The result covers yearly totals per agency. It does not say that emissions can never be predicted.
2. Only agencies that report fuel are included, so small and rural agencies are not.
3. CO₂ is calculated from reported fuel, not measured.
4. NTD does not say which gallon unit it uses for natural gas. This could change national bus CO₂ by about 3.6%, but not the
   comparison between methods.

---

## 10. Where to find everything

All of it is on GitHub in the branch `pipeline_2`:

| File | Content |
|---|---|
| `docs/A2_research_chapter.md` | **The full study in one document** |
| `docs/A2_phase4_0.md`, `docs/A2_phase4_1.md` | Data checks and cleaning |
| `docs/A2_phase5_0_success_criteria.md` | The fixed rules and targets |
| `docs/A2_phase5_1.md`, `docs/A2_phase5_2.md` | Simple methods and models |
| `docs/A2_phase5_3_step1.md`, `docs/A2_phase5_3_step2.md` | CO₂ per mile and fleet age |
| `docs/A2_fuel_gate_results.md`, `docs/A2_passenger_gate_results.md` | The two new ideas |
| `src/ntd/`, `src/ai2/`, `tests/` | Code and tests |
