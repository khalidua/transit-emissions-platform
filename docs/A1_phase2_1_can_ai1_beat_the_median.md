# AI Pipeline 1 — Phase 2.1: Can AI 1 beat the simple methods?

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Pipeline:** AI 1 — Real-world bus travel times (speed model)
**Author:** Omar Hazem
**Date:** 21 Dec 2026
**Trigger:** Aaron Brethorst's round 2 review (20 Dec 2026), section "AI 1: bus speeds"
**Code and outputs (local, gitignored):** `data/interim/ai1_phase2_1/`, `data/interim/ai1_clip_check/`,
`data/interim/ai1_rolling_check/`

> **Correction, 26 Dec 2026.** MBTA's times for June – December 2024 are 5 hours ahead, which was found after this report was
> written. The numbers below were measured with the wrong hours in those months. **Use the corrected full-network results in
> `docs/A1_phase2_2_full_network_and_co2.md` (section 1.1) instead.** The no-history result (−30.5% vs the timetable) was
> repeated and did not change; the gain when planning ahead is smaller than shown here.

---

## 1. Short answer

**Yes. AI 1 beats the strongest simple method in all three situations a planner can face.** How much it wins depends
on the situation.

| Situation | Strongest simple method | Best AI 1 method (chosen on validation) | AI 1 vs strongest simple method (2025) |
|---|---|---|---|
| **No history** (routes the model never saw) | B2, generic lookup: 79.81 s | No-history LightGBM: **70.96 s** | **−11.1%** (−30.5% vs timetable) |
| **Planning ahead** (history 90 days old) | B1, fixed median: 63.98 s | 90% AI 1 + 10% rolling median: **60.62 s** | **−5.3%** (−8.1% vs rolling median) |
| **Fresh history** (0 days old) | Rolling 28-day median: 56.72 s | Correction model: **55.51 s** | **−2.1%** |

Every improvement in the table is statistically real: its 95% bootstrap interval, built by resampling whole service
days, lies entirely below zero.

How to read this:
- **Fresh history:** the median is very hard to beat. AI 1 wins only by about 2% (1.2 s per segment trip). The win is
  real and holds on all five routes, but it is small.
- **Planning ahead:** AI 1's advantage grows as the history gets older (section 4).
- **No history:** this is where AI 1 matters most. The median cannot work there at all, and AI 1 cuts the error by
  30% compared with the timetable.

The frozen target for routes without history (**T5**) is met, including its stretch target. The primary target
(**T1**, at least 10% better than the fixed median) is met on fresh data by both AI 1 (−11.7%) and the correction
model (−13.2%).

---

## 2. Why this question came up

In round 2, Aaron wrote that *"the historical median is the useful feature. The learned model is not yet better than
the median."* He is right about the evidence we had then. On fresh 2025 data (five routes), AI 1 averaged 56.50 s per
segment trip and the rolling 28-day median 56.72 s. That is only 0.2 s apart (−0.4%), and the bootstrap interval
crosses zero, so it is a statistical tie.

The DSAI requirement needs a working AI component. So we asked whether AI 1 can beat the strongest simple method
somewhere, honestly, and where. We tested two ideas:
1. **No-history intervals.** Where there is no history, the median does not exist, and the platform falls back to the
   timetable. Can AI 1 fill these gaps better?
2. **A correction model.** Instead of competing with the median, LightGBM learns how to correct it.

---

## 3. Test 1 — Where there is no history

### 3.1 Why it matters
In the 16 December 2026 platform run, **26% of checkpoint intervals (20,364 of 76,960) had no historical median** and
used timetable speeds. The timetable is the worst method: about 86–102 s of error per segment trip.

No history happens in three ways:
- a route the agency has never recorded
- a new stop pair after a route change
- a new route

### 3.2 Set-up (frozen in advance)
This is target **T5** of `src/ai1/eval_spec.json`, frozen on 4 Dec 2026, before any of these results.

- **Model.** LightGBM median, with no segment identity and no recent behaviour. Weather is also excluded, because it is
  unknown when planning. The model uses only what the timetable and the map give: scheduled time, distance, hour, day,
  position on the route, calendar, and road features (signals, crossings, road class).
- **Training.** Jan 2022 – Jun 2024, on all routes that are **not** held out (a 2 M-row sample).
- **Validation.** Jul – Dec 2024. It was used for early stopping and to choose between two feature sets.
- **Test.** All of 2025, scored once:
  - **the 29 held-out routes**, never used for training
  - **new segments** on familiar routes (stop pairs first seen in 2025)
  - **the two 2025-only routes** (712, 713)
- **Comparators.**
  - B0: the timetable
  - B2: generic lookup (scheduled time × median actual/scheduled ratio, by last-segment flag, timetable-speed band,
    day type and hour), fitted on the same training routes
- **Pass rule (T5).** Lower MAE than both B0 and B2. The stretch target is −15% vs B0.

### 3.3 Feature choice (validation, held-out routes, Jul – Dec 2024)

| Method | MAE (s) |
|---|---|
| B0 timetable | 98.57 |
| B2 generic lookup | 83.48 |
| AI 1 no-history, PoC features (M-06) | 77.52 |
| **AI 1 no-history + calendar, segment, road features** | **75.00** ← chosen |

### 3.4 Results (test 2025)

| Scope | Segment trips | B0 timetable | B2 generic | **AI 1 no-history** | vs B0 [95% CI] | vs B2 [95% CI] |
|---|---|---|---|---|---|---|
| **29 held-out routes** | 3,418,068 | 102.02 s | 79.81 s | **70.96 s** | **−30.5%** [−30.8, −30.1] | **−11.1%** [−11.3, −10.8] |
| New segments, familiar routes | 26,122 | 158.88 s | 158.47 s | **123.16 s** | **−22.5%** [−23.7, −21.3] | **−22.3%** [−22.9, −21.7] |
| New routes 712 and 713 | 71,471 | 141.51 s | 135.26 s | **127.70 s** | **−9.8%** [−11.3, −8.0] | **−5.6%** [−6.2, −5.0] |

- **Speed error** on held-out routes (km/h, weighted by length): timetable 7.00, B2 6.05, **AI 1 5.09**.
- **Route by route:** AI 1 beats the timetable on **28 of 29** held-out routes (median route −28%). The exception is
  route 429 (+3.4%). It beats B2 on **26 of 29**. The exceptions are routes 83 (+16.6%), 97 (+3.6%) and 108 (+0.5%).
- **What the model uses (share of gain):**
  - scheduled time 48%
  - distance 30%
  - last-segment flag 6%
  - hour 4%
  - signals per km 3%
  - crossings per km 3%
- **Verdict: T5 met**, including the stretch target (−30.5% against −15%).

### 3.5 Limits
- The no-history model predicts trips **too fast** on average: its bias is −24 s per segment trip. A calibration step
  could remove part of its error.
- The 10th–90th percentile range has not been checked for this model (target T4).
- The test covers **other routes in the same city**. It does not show that the model transfers to another agency
  (for example, Cairo).

---

## 4. Test 2 — A correction model on top of the rolling median

### 4.1 Idea
The rolling 28-day median already captures most of what is predictable. So LightGBM does not predict the travel time
from scratch. It predicts the **correction**: *actual time − rolling median*. The final prediction is
*rolling median + correction*. The model starts at the median's accuracy and only has to learn when the median is
wrong, for example on holidays, at certain hours, or on segments where the median is usually biased.

### 4.2 Set-up
- **Data.** The five development routes (1, 28, 39, 66, 111), with the same splits and the same training and
  validation samples as the planning-ahead test of 20 Dec.
  - **Training:** Jan 2022 – Jun 2024, 30% sample (2.3 M rows).
  - **Validation:** Jul – Dec 2024, 35% sample.
  - **Test:** all of 2025 (3.1 M segment trips).
- **Data ages:** 0, 7, 30, 90 and 180 days. At age *L*, every method sees only observations that are at least *L*
  days old.
- **Methods at each age.** All use the same delay.
  - **R28med:** rolling 28-day median of segment × day type × hour, with B1 as fallback. This is the method to beat.
  - **R365med, B1_time, B0:** the other simple methods.
  - **AI1:** direct LightGBM, as in the planning-ahead test. It was retrained here, and its test errors reproduce the
    earlier run exactly.
  - **CORR:** correction model. Its inputs are AI 1's inputs without weather, plus the rolling median itself, the
    median ÷ scheduled time, the number of observations behind the median, and a fallback flag.
  - **BLEND:** *w* × AI1 + (1 − *w*) × rolling median, with *w* chosen on validation.
- **Selection.** At each data age, the final method and the blend weight were **chosen on validation**. Only then was
  2025 scored.

### 4.3 Validation (Jul – Dec 2024), MAE in seconds

| Data age | R28med | AI1 | CORR | BLEND (w) | Chosen |
|---|---|---|---|---|---|
| 0 days | 56.17 | 55.43 | **54.82** | 55.08 (0.6) | CORR |
| 7 days | 57.14 | 56.45 | **55.81** | 55.98 (0.6) | CORR |
| 30 days | 60.12 | 58.19 | **57.70** | 57.84 (0.7) | CORR |
| 90 days | 69.33 | 62.50 | 62.58 | **62.46** (0.9) | BLEND |
| 180 days | 80.36 | **67.37** | 68.86 | 67.37 (1.0) | AI1 |

### 4.4 Test 2025 (five routes, 3,099,687 segment trips), MAE in seconds

| Data age | R28med | R365med | B1_time | B0 | AI1 | CORR | BLEND | **Chosen vs R28med** [95% CI] | **Chosen vs strongest simple method** |
|---|---|---|---|---|---|---|---|---|---|
| 0 days | 56.72 | 61.81 | 63.98 | 85.66 | 56.50 | **55.51** | 55.93 | **−2.1%** [−2.7, −1.7] | −2.1% (R28med) |
| 7 days | 57.73 | 62.07 | 63.98 | 85.66 | 57.32 | **56.46** | 56.79 | **−2.2%** [−2.8, −1.7] | −2.2% (R28med) |
| 30 days | 60.25 | 62.81 | 63.98 | 85.66 | 58.69 | **58.48** | 58.36 | **−3.0%** [−3.7, −2.3] | −3.0% (R28med) |
| 90 days | 65.99 | 64.03 | 63.98 | 85.66 | 60.67 | 61.52 | **60.62** | **−8.1%** [−9.2, −7.1] | **−5.3%** [−6.0, −4.3] (B1) |
| 180 days | 71.29 | 64.86 | 63.98 | 85.66 | **61.63** | 63.39 | 61.63 | **−13.6%** [−14.8, −12.4] | **−3.7%** [−4.3, −3.1] (B1) |

Points to note:
- **The method chosen on validation beat the strongest simple method at every data age.** All intervals lie below
  zero.
- **On fresh data, the correction model turns a tie into a real win.**
  - Direct AI 1 vs rolling median: −0.4%, interval [−1.0, +0.2], so not significant.
  - Correction model vs rolling median: −2.1%, interval [−2.7, −1.7].
  - It wins on **all five routes**, by −1.6% to −3.0%.
- **With old data, the correction idea stops helping.** The median it starts from is stale, so the direct model is
  better there. Validation picked the right method at each age.
- **Most important correction inputs (fresh data):**
  - segment identity 28%
  - public holiday 9%
  - median ÷ scheduled time 8%
  - the median itself 7%
  - hour 7%

  So the model mainly learns segments where the median is biased, and days such as holidays where last month's median
  is not representative.

### 4.5 The selection gate from the design documents
The gate says a model is offered only if it is at least 10% better than the fixed median (B1), at least 25% better
than the timetable, and better than the relevant rolling median (a tie favours the median).

| Data age | Method | vs B1 (≥10%) | vs timetable (≥25%) | vs rolling median | Gate |
|---|---|---|---|---|---|
| 0 days | CORR | −13.2% ✓ | −35.2% ✓ | −2.1% ✓ | **Pass** |
| 7 days | CORR | −11.8% ✓ | −34.1% ✓ | −2.2% ✓ | **Pass** |
| 30 days | CORR | −8.6% ✗ | −31.7% ✓ | −3.0% ✓ | Fail (10% vs B1) |
| 90 days | BLEND | −5.3% ✗ | −29.2% ✓ | −8.1% ✓ | Fail (10% vs B1) |
| 180 days | AI1 | −3.7% ✗ | −28.1% ✓ | −13.6% ✓ | Fail (10% vs B1) |

The "10% better than B1" clause comes from the frozen T1 target, which was written for fresh data. At 30 days and
older, B1 itself becomes the strongest simple method, and AI 1 beats it by 4–9% instead of 10%. Do not change the
gate because of this result. The honest statement is: *at 30–180 days AI 1 is the most accurate method but does not
reach the 10% margin.*

---

## 5. Related round 2 findings on AI 1

### 5.1 The historical median beats the timetable on 2025 data
On the five routes in 2025:
- The fixed median B1 is **25.3%** better than the timetable (63.98 s vs 85.67 s).
- The rolling 28-day median is **33.8%** better (56.72 s vs 85.67 s).

### 5.2 Why 8.2% of the historical-median speeds were clipped (Appendix C of Milestone 6)
We rebuilt the 16 December run. It reproduces the run exactly: 380,243 segment rows, 76,960 checkpoint intervals and
1,517 trips without a checkpoint pair.

- 23,578 rows were clipped (Appendix C: 23,152). **23,573 were cut down to 80 km/h; only 5 were raised to 2 km/h.**
- **The cause is the timetable split, not the median.**
  - 99.9% of clipped rows were already at 60 km/h or more in the **timetable** (median 76 km/h).
  - They are short links (median 180 m) that gtfs2emis gives only 5–13 s, because MBTA stop times are rounded to the
    minute.
  - A normal ratio (median 1.21) then pushes them past 80.
  - Over a whole interval, the median-based speed is normal (median 25.5 km/h); only 0.07% of intervals exceed
    80 km/h.
- gtfs2emis already clamps speeds to 2–80 km/h (`transport_model(min_speed = 2, max_speed = 80)`). So 869 timetable
  rows were also capped, even though Appendix C reports 0.
- **Fix:** give every link in a checkpoint interval one speed (interval distance ÷ predicted interval time). The
  clipped rows drop from 23,578 to **13**.

### 5.3 Age of the history
The 16 December 2026 run used Jan–Mar 2024 history, about 33 months old. Scored on Oct–Dec 2025 observations
(timetable MAE 95.69 s):

| Median built from | Approximate age | Intervals covered | MAE | vs timetable |
|---|---|---|---|---|
| Jan – Mar 2024 | 21 months | 85.0% | 71.37 s | −25.4% |
| Apr – Jun 2025 | 6 months | 98.2% | 62.16 s | −35.0% |
| Jul – Sep 2025 | 3 months | 99.7% | 60.03 s | −37.3% |

Fresher history is much better. For the 16 December run, an Oct–Dec 2025 median would raise interval coverage from
74.1% to 82.1%. It would also cut the share of intervals whose timetable changed by more than 30 s from 61% to 33%.

---

## 6. What this means for the project

AI 1 is the **travel-time component**, with one simple rule: *use the best qualified source for each interval*.

| Situation | Source the platform should use | Evidence |
|---|---|---|
| Fresh local history (≤ 7 days old) | Correction model on top of the rolling median (falls back to the median if not qualified) | −2.1% vs rolling median, −13.2% vs B1, −35% vs timetable |
| Planning ahead (30–180 days old) | AI 1 (direct, or blended with the median) | −3% to −5% vs the strongest simple method; −8% to −14% vs the rolling median |
| No history (new or unrecorded routes, new stop pairs) | AI 1 no-history | −30.5% vs timetable, −11.1% vs generic lookup; T5 met |
| Model not qualified | Rolling median, then timetable | — |

For the presentation:
> "The historical median gives most of the gain over the timetable. AI 1 adds value in three measured ways. It
> corrects the median on fresh data (−2%). It is the most accurate method when planning months ahead (−5%). And it
> replaces the timetable where no history exists (−30%)."

This is consistent with Aaron's advice: the median is the headline, and the model is offered only where it passes its
test.

---

## 7. Caveats (read before quoting the numbers)

1. **Test 2 used only the five development routes,** which were examined many times during development. The frozen T1
   target is defined on *all non-held-out routes*. The correction model must be rerun on the full network before T1
   can be claimed formally.
2. **The 2025 test year has been looked at before:**
   - in the rolling-median check (20 Dec)
   - in an informal look at a 50/50 blend earlier on 21 Dec

   In this phase every choice was made on validation, but the earlier views weaken the "scored once" rule. Test 1
   (held-out routes) is the cleaner result: those routes were never used for modelling.
3. **The gain on fresh data is small in absolute terms,** about 1.2 s per segment trip. Its effect on emissions has not
   yet been measured. The no-history gain (about 31 s per segment trip) is the one most likely to change emission
   estimates.
4. **Training-time fallback.** In training rows without a rolling median, the correction model's base fell back to B1,
   which is fitted on the training period. This affects 0.3% of rows at 0 days and 21% at 180 days. It makes the
   correction smaller, not larger, so the result is conservative.
5. **Weather was excluded** from both new models, because it is unknown when planning. The direct AI 1 includes it;
   Phase 1.2 found its effect is about zero.
6. **Uncertainty ranges** (10th–90th percentile coverage, T4) are not yet checked for the new models.

---

## 8. Next steps

1. Run test 2 on all non-held-out routes, which is the formal T1 scope.
2. Check the 10th–90th percentile coverage of both new models (T4), and the bias of the no-history model.
3. In the platform run:
   - replace the timetable fallback (26% of intervals) with AI 1 no-history
   - use one speed per checkpoint interval (the clipping fix)
   - build the median from 2025 history

   Then measure how much the CO₂ estimate changes.
4. Ask Dr. Ghalwash whether this framing satisfies the DSAI AI-component requirement. Aaron suggests the same
   question for AI 2.

---

## 9. Files

| File | Content |
|---|---|
| `data/interim/ai1_phase2_1/exp1_nohistory.py` | Test 1 script |
| `data/interim/ai1_phase2_1/exp1_summary.csv`, `exp1_*_by_route.csv`, `exp1_log.txt` | Test 1 results |
| `data/interim/ai1_phase2_1/exp2_correction.py` | Test 2 script |
| `data/interim/ai1_phase2_1/exp2_validation.csv`, `exp2_test.csv`, `exp2_by_route_lag{0,90}.csv`, `exp2_log.txt` | Test 2 results |
| `data/interim/ai1_clip_check/` | Clipping and data-age analysis (section 5) |
| `data/interim/ai1_rolling_check/` | Rolling-median and planning-ahead test (20 Dec), reused by test 2 |

Run from the repository root:

```bash
PYTHONPATH=. python data/interim/ai1_phase2_1/exp1_nohistory.py data/interim/ai1_phase2_1   # about 1 min
PYTHONPATH=. python data/interim/ai1_phase2_1/exp2_correction.py data/interim/ai1_phase2_1  # about 7 min
```

Both stay under 3 GB of RAM.
