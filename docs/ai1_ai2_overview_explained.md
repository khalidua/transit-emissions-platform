# AI Pipelines 1 and 2: What We Did and What We Found (Simple Explanation)

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Author:** Omar Hazem
**Date:** 5 Dec 2026

---

## The big picture

Our platform estimates how much CO₂ buses produce. It uses a free tool called **gtfs2emis**, which reads a city's bus
**timetable** (GTFS) and calculates emissions from it.

- **AI 1** fixes a weakness in that calculation: the speeds it assumes.
- **AI 2** forecasts each agency's bus CO₂ for the next 1–2 years.

---

# AI pipeline 1: real bus speeds (Boston, MBTA)

**The question:** gtfs2emis takes bus speeds from the timetable. Are timetable speeds correct, and can AI predict the
real speeds better?

| Step | What we did | Finding | What it means |
|---|---|---|---|
| **1.0 Data check** | Checked 4 years of MBTA data on when buses actually arrived (110 million rows) | 93% of rows have a real time, and 96.6% match the timetable | **The data is good enough** to build AI 1, so the answer was GO |
| | Compared timetable times with real times | Overall, the timetable looks right (average ratio ≈ 1.0) | **But that average is misleading** (next row) |
| | Looked inside the routes | Mid-route, buses are slower than the timetable says (about 10% slower). On the last stretch before the terminal they look much faster, because the timetable adds **padding** there | The two errors **cancel out** in the average, so the timetable *looks* right while being wrong almost everywhere |
| | Checked the effect on emissions | City-wide CO₂ changes only about 1%, but about 40% of street segments are off by more than 10% (mid-route −5% CO₂; last stretch +18% CO₂, +30% NOx) | AI 1's value is **where and when** emissions happen (street level, rush hour), not the city total |
| **1.1 Cleaning** | Cleaned all 157 routes | Kept 84.1 million of 92.1 million segments (91%); found and removed a date where MBTA listed every stop twice (9 Dec 2024) | A clean dataset to train on |
| **Proof of concept** | Compared simple methods with a first AI model on 5 routes | Timetable: 85.7 s off per segment. "Past average for this segment and hour" (**B1**): 64.0 s. AI model: 62.4 s | The AI beat the timetable by 27%, but only **just** beat the past average (−2.4%). It needed better information |
| **1.2 Features** | Added information: recent behaviour (the last 4 weeks), calendar, weather, road type | AI: **56.5 s**, which is **−34% vs the timetable** and **−11.7% vs the past average** | **AI 1 works.** Almost all of the gain comes from **recent behaviour**: how that segment ran in the last 4 weeks |
| | | Weather and road type added almost nothing | Surprising but honest: on these routes buses aren't much slower in rain or snow |
| | | On brand-new routes with no history, AI is only about 12% better than the timetable | **Weak spot:** routes with no history (and later, cities like Cairo) are harder |
| **2.0 Rules** | Locked the targets before the full training | Must be ≥10% better than the past average and ≥25% better than the timetable; the 80% range must catch 75–85% of real values | The target is fair, and early results suggest it's reachable |

**AI 1 in one sentence:** timetable speeds are wrong in ways that hide each other. An AI that watches recent bus
behaviour predicts real speeds much better, which gives street-level emissions that are more accurate.

---

# AI pipeline 2: forecasting bus CO₂ (all of the US)

**The question:** using fuel data that US agencies report every year (the National Transit Database, NTD), can AI
forecast each agency's bus CO₂ for the next 1–2 years?

| Step | What we did | Finding | What it means |
|---|---|---|---|
| **4.0 Data check** | Checked 11 years of NTD fuel data (2015–2025) | 478 bus agencies; 363 reported every year. These agencies run about 90% of US bus miles | **Enough history** for the full design, so the answer was GO |
| | Calculated CO₂ from fuel | US bus CO₂ fell from 5.11 million t (2015) to 4.14 (2021, COVID), then rose to 4.49 (2025) | The numbers are realistic and tell a clear story |
| | Looked for problems | Typos (e.g. Chicago 2015 reported 16 thousand gallons instead of 16 million), agencies merging, fuel types relabelled | The data needs careful cleaning |
| | One open question | Natural gas (CNG) is reported in "gallon equivalents", but NTD doesn't say whether of petrol or of diesel | Affects national CO₂ by about 3.5%; we keep both versions. It doesn't affect forecast accuracy |
| **4.1 Panel** | Built one clean table: one row per agency per year | 4,385 usable agency-years from 456 agencies; **333 agencies have all 11 years clean**. Every known typo was caught, and electric fleets were kept | **The data is ready** for AI 2 |
| | Mergers | 5 mergers and 2 reporting changes are marked as "breaks" | The AI won't confuse a merger with real growth |
| | Trend | The typical agency went from 2.45 to 2.10 kg CO₂ per mile (2015 → 2025) | Buses are getting cleaner (newer, hybrid, electric). This is what AI 2 should learn |
| **5.0 Rules** | Tested the simple guesses on past years | "Same as last year" is only **8.5% off** at 1 year and beats the other simple guesses every year | **Hard to beat**, so the target is **5% better (minimum), 10% (stretch)** |
| | | Electric fleets made one % error reach 20,000% | Each agency's error is **capped at 100%**, so one agency can't ruin the score |

**AI 2 in one sentence:** the data is clean and the rules are fixed. Bus CO₂ changes slowly, so "same as last year" is
a strong rival. AI 2 has to win by spotting agencies whose fleets are changing (new buses, hybrids, electric).

---

## What it means for the project

1. **AI 1 already meets its main target** on 5 routes. Next, we prove it on all routes (Phase 2.1/2.2).
2. **AI 2's data and rules are ready.** Next comes Phase 5.1 (simple guesses on the test years), then the model.
3. **Two honest limits to mention to the supervisors:**
   - AI 1 is weaker on routes with no history.
   - AI 2's simple rival is strong, which is why its target is 5%, not 10%.
4. **For the SRS:** AI 1's targets match it. **AI 2's targets need updating** (10% → 5% minimum, 10% stretch).

---

## Where to find the details

| Pipeline | Report |
|---|---|
| AI 1 | `A1_phase1.md` (data check), `A1_phase1_1.md` (cleaning), `A1_poc.md` (proof of concept), `A1_phase1_2.md` (features), `A1_phase2_0_success_criteria.md` (rules), `ai1_phase1.1_explained.md` |
| AI 2 | `A2_phase4_0.md` (data check), `A2_phase4_1.md` (panel), `A2_phase5_0_success_criteria.md` (rules) |

AI 1 reports are on branch `pipeline_1`; AI 2 reports are on branch `pipeline_2`.
