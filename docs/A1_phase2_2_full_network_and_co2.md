# AI Pipeline 1 — Phase 2.2: Full Network Test and Effect on CO₂

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Pipeline:** AI 1 — Real-world bus travel times
**Author:** Omar Hazem
**Date:** 25 Dec 2026, corrected on 26 Dec 2026 (section 1.1)
**Follows:** `docs/A1_phase2_1_can_ai1_beat_the_median.md` and `docs/A1_experiment_results.md`
**Code:** `src/ai1/phase2_2/`, tests in `tests/` · **Outputs (local, gitignored):** `data/interim/ai1_phase2_2_clockfix/`; first version in
`data/interim/ai1_phase2_2/`

---

## 1. Short answer

- **AI 1 meets its frozen targets on the full network.** On 117 routes and 18.3 million trips from 2025, its error is
  40.1% lower than the timetable and 13.8% lower than the fixed historical median.
- **Against the strongest simple method the gain is small:** 2.2% on fresh data, and 1–2.5% when the data is older.
- **AI 1 does not make the network's total CO₂ more accurate.** The timetable total is already within 1%.
- **AI 1 shows much better where the CO₂ is produced.** The error per road segment falls from 11.8% to 4.4% with
  fresh history, and from 12.7% to 7.6% on routes with no history.
- **For CO₂, use the versions that predict the average time.** The main models predict the typical (median) time,
  which makes CO₂ too low.

### 1.1 Correction of 26 Dec 2026: a clock error in the source data

**The error.** In MBTA's files, every scheduled and actual time from 1 June to 31 December 2024 (214 days) is **5 hours
ahead** of Boston time. A bus that left at 5:06 is written as 10:06. Travel times are correct; the hour of the day is not.
We found it while matching trips to the October 2024 timetable, not by looking at model scores.

**What it affected.** One of the 30 training months, all validation data, the recent history of early 2025 trips, and all
trips used for the CO₂ results. With the wrong hours in the validation data, training also stopped too early: the main
model had 150 trees, and has 1,100 after the correction.

**What we did.** We subtracted 5 hours on those days, rebuilt the data, and repeated every step of this phase and the
no-history test of Phase 2.1. The rules were written first (`plans/plan_clock_correction.json`): same settings, same
choice rules, 2025 scored once more, and the new numbers replace the old ones whatever they show. The build now stops if
the first buses of a day leave at an impossible hour.

**What changed.** The conclusions hold. All numbers below this section are the corrected ones.

| Result | First version (wrong clock) | **Corrected** |
|---|---|---|
| AI 1 vs timetable (T3) | −39.6% | **−40.1%** |
| AI 1 vs fixed median (T1) | −13.2% | **−13.8%** |
| AI 1 vs rolling 28-day median | −2.4% | **−2.2%** |
| AI 1 vs strongest simple method, data 30 / 90 / 180 days old | −3.7% / −2.8% / −1.9% | **−2.4% / −1.3% / −2.0%** |
| Trips inside the 10–90% range (T4) | 79.7% | **79.0%** |
| No history, vs timetable (T5) | −30.5% | **−30.5%** |
| No history, vs generic lookup (T5) | −11.1% | **−11.1%** |
| CO₂ error per road segment, fresh history | 4.5% | **4.4%** |
| CO₂ error per road segment, 90 days | 5.8% | **5.3%** |
| CO₂ error per road segment, no history | 8.1% | **7.6%** |

- **Weaker than before:** the gain when the data is 30 or 90 days old, because the simple methods improved more than AI 1.
- **Stronger than before:** CO₂ with 90-day-old history. AI 1 now clearly beats the rolling average; before, they were
  equal.
- **Not rerun:** the 5-route results of the proof of concept, Phase 1.2 and Phase 2.1 (its tests with history). They
  were built with the wrong clock and are replaced by this report.

---

## 2. Why this phase was needed

Phase 2.1 left three open points:

1. The history results came from only 5 routes, but target T1 is defined on all routes that are not held out.
2. The models predicted trips too fast on average.
3. The effect on CO₂ had not been measured.

---

## 3. Part 1: test on all routes

### 3.1 Set-up

| Item | Value |
|---|---|
| Routes | All except the 29 held-out routes and the 2025-only routes 712 and 713: 118 in training, 117 in the 2025 test |
| Training | Jan 2022 – Jun 2024, a random 8.8 million of 44.2 million rows |
| Validation (all choices) | Jul – Dec 2024, 2.2 million rows |
| Test | All of 2025, 18.3 million segment trips, scored once, then once more after the correction |
| Model | LightGBM, same settings as Phase 2.1, no new tuning |

The rules were written before any 2025 trip was scored (`plan.json`). The choices and the model files were then locked
(`selection.json`, copied to `plans/selection_2025_test_corrected.json`).

**Changes from Phase 2.1:** a larger training sample, because there are now 2,151 segments, and no weather inputs,
because weather is unknown when planning and had almost no effect.

**"AI 1" in this part** is the method with the lowest validation error at each data age:
- **0 and 7 days:** the **correction model**, which is the rolling 28-day median + a learned correction.
- **30, 90 and 180 days:** a **blend** of the direct model (80–90%) and the rolling median.

### 3.2 Frozen targets

| Target | Compared with | Needed | Result | Met? |
|---|---|---|---|---|
| **T1** (main) | Fixed historical median | −10% | **−13.8%** [−14.1, −13.5] | Yes. Stretch (−15%) not met |
| T2 | Original plan's speed-factor median | −10% | −35.0% [−35.4, −34.6] | Yes, with stretch |
| T3 | Timetable | −25% | −40.1% [−40.2, −39.9] | Yes, with stretch |
| T4 | Trips inside the 10–90% range | 75–85% | 79.0% | Yes, with stretch |
| T5 | No history, vs timetable and generic lookup | Lower than both | −30.5% and −11.1% | Yes, with stretch |
| T6 | Every reporting group | None worse than the timetable | None | Yes, with stretch |

Without the 5 development routes, T1 is also −13.8%, so the result does not depend on them.

**T5 in detail** (29 held-out routes, 3.4 million trips): the timetable's error is 102.0 s, the generic lookup's 79.8 s and
AI 1's 70.9 s. AI 1 beats the timetable on 28 of the 29 routes and the lookup on 24. On new segments of familiar routes it
is 24.8% better than the timetable, and on the new routes 712 and 713 10.7% better. It still predicts these trips 23 s too
fast on average.

### 3.3 Average error per segment trip, fresh data

| Method | Error (s) |
|---|---|
| Timetable | 94.9 |
| Fixed median | 65.9 |
| Rolling 28-day median | 58.1 |
| **AI 1** | **56.9** |

AI 1 beats the timetable and the fixed median on all 117 routes, and the rolling median on 112. The exceptions are the
Silver Line routes 742 (8.0% worse) and 743 (1.4% worse), and routes 120, 171 and 121 (less than 1% worse).

### 3.4 When the data is older

| Data age | Strongest simple method | Its error (s) | AI 1 (s) | AI 1 gain |
|---|---|---|---|---|
| 0 days | Rolling 28-day median | 58.1 | 56.9 | −2.2% |
| 7 days | Rolling 28-day median | 58.9 | 57.5 | −2.4% |
| 30 days | Rolling 365-day median | 60.3 | 58.8 | −2.4% |
| 90 days | Rolling 365-day median | 61.3 | 60.5 | −1.3% |
| 180 days | Rolling 365-day median | 62.6 | 61.4 | −2.0% |

Every gain is statistically significant, but small. **The planning gain is much smaller than the 5-route test of Phase 2.1
suggested (−3.0% to −5.3%), so these numbers replace it.**

**The stricter gate in the design documents** also asks for 10% over the fixed median. AI 1 passes it for data up to
30 days old (−13.8%, −12.8% and −10.8%), but not at 90 days (−8.3%) or 180 days (−6.9%).

---

## 4. Part 2: typical time or average time?

The correction model predicts trips **15.3 s too fast** on average in 2025. This is expected from a median model.

**Example.** Four trips take 4, 4, 4 and 12 minutes. The typical (median) time is 4 minutes, but the average is 6.
The median is best for one trip. The average is what totals such as CO₂ depend on.

We therefore trained versions that predict the **average** (squared error instead of absolute error), using 2024 data
only. The measure is the error in total time per route, day type, hour and month.

| Method | History, 0 days | History, 90 days | No history |
|---|---|---|---|
| Timetable | 7.7% | 7.7% | **7.1%** |
| Rolling 28-day average | 3.3% | 6.5% | — |
| AI 1, typical time (main model) | 5.7% | 7.1% | 9.5% |
| AI 1, typical time × one constant | 3.5% | **4.7%** | — |
| AI 1, average time | **3.1%** | **4.7%** | 7.7% |

*History: Oct – Dec 2024. No history: the 29 held-out routes, Jul – Dec 2024.*

- **With history,** the average-time version fixes the problem. On fresh data it is about as good as the simple rolling
  average; with 90-day-old history it is clearly better.
- **With no history,** the timetable still has the best route totals. Per road segment, however, its error is 26.1%,
  against 15.2% for the average-time AI 1. It gives too little time mid-route and too much on the last segment.
- **What our own rule chooses.** The rule written beforehand allows at most 2% average error in total time. With
  90-day-old history the average-time version is 2.1% too fast, so it just fails. The rule picks the typical-time model
  multiplied by one constant instead, and the timetable for routes with no history. The CO₂ test below was planned with
  the average-time version and a close variant of the scaled one (one constant per hour band and last segment). Their CO₂
  errors are almost equal: 4.4% and 4.5% per road segment on fresh data, 5.3% for both at 90 days.

**A correction we made.** The first comparison also tested scaling the current model by a constant. Those constants
were fitted partly on later months, which was unfair, so we repeated it with older data only. Both versions are kept
(`bias_validation.csv`, `bias_fair.csv`).

---

## 5. Part 3: effect on CO₂

### 5.1 Set-up

The same trips were given to the emission factors of gtfs2emis 0.2.0 several times: once with each method's travel
times, and once with the **observed** times. The closer a method is to the observed-times result, the better.

- **Fleet:** MBTA buses from the 2024 NTD vehicle inventory (1,062 buses: 84% diesel, 16% CNG). Hybrids are counted as
  diesel, because gtfs2emis has no US hybrid bus.
- **Trips:** 1.08 million with history (Oct – Dec 2024) and 1.56 million on the 29 held-out routes (Jul – Dec 2024).
- **Check:** our calculation matches the package's own `emission_model()` on 20,000 trips.

### 5.2 Results for CO₂

| Situation | Error in | Timetable | Best simple method | AI 1, average time |
|---|---|---|---|---|
| **History, 0 days** | Network total | −0.8% | −0.5% | +0.4% |
| | Route and hour | 3.9% | 2.3% | **2.1%** |
| | Road segment | 11.8% | 4.7% | **4.4%** |
| **History, 90 days** | Network total | −0.8% | −0.1% | −0.1% |
| | Route and hour | 3.9% | 3.3% | **2.6%** |
| | Road segment | 11.8% | 5.8% | **5.3%** |
| **No history** | Network total | +0.8% | +0.2% | −0.2% |
| | Route and hour | 3.9% | 4.8% | 3.8% |
| | Road segment | 12.7% | 9.4% | **7.6%** |

*Best simple method: rolling median at 0 days, rolling average at 90 days, generic lookup with no history.*

### 5.3 Is the difference real?

| AI 1 (average time) against | Route and hour | Road segment |
|---|---|---|
| Timetable, 0 days | −46.1% [−49.0, −43.0] | −63.1% [−64.8, −61.2] |
| Rolling median, 0 days | −8.3% [−10.9, −5.4] | −8.0% [−9.4, −6.7] |
| Timetable, 90 days | −34.2% [−38.4, −30.0] | −55.2% [−57.4, −52.7] |
| Rolling average, 90 days | −23.1% [−26.8, −19.2] | −8.1% [−10.0, −6.2] |
| Timetable, no history | −0.7% [−14.8, +15.9], no clear difference | **−40.1% [−46.2, −32.3]** |
| Generic lookup, no history | −19.8% [−33.5, −5.3] | −19.3% [−25.3, −12.8] |

With no history, AI 1 is better than the timetable per road segment on 26 of the 29 routes.

### 5.4 What we learn

- **The network total barely changes.** The timetable's errors cancel out. It puts about 18–20% too much CO₂ on last
  segments and 4–5% too little on the rest of the route.
- **AI 1 mostly fixes the location of the emissions.** This matters for maps, bus lanes and exposure of people near
  the road.
- **The typical-time no-history model gives too little CO₂.** Its total is 2.4% too low, against 0.2% for the average-time
  version, so use the average-time version for CO₂.
- **NOx and PM2.5 show the same pattern.** Per road segment with fresh data, the NOx error falls from 19.0% to 6.9%
  and the PM2.5 error from 13.9% to 5.0%.

---

## 6. What the platform should use

| Situation | For CO₂ and other emissions | For the travel time of one trip |
|---|---|---|
| Fresh history | AI 1, average time (fallback: rolling median) | AI 1, correction model |
| History about 3 months old | AI 1, average time (fallback: rolling 28-day average) | AI 1, blend (fallback: rolling 365-day median) |
| No history | AI 1, average time | AI 1, no-history model |
| Only the network total is needed | The timetable is enough | — |

**For the presentation:**
> "AI 1 predicts bus travel times with about 40% less error than the timetable. It does not change the network's total CO₂ much,
> but it shows where and when the emissions happen far more accurately, even on routes with no recorded history."

---

## 7. Limits

1. **The average-time versions have not had a final test.** They were chosen on 2024 data. The 2025 test year is
   already used, so the clean check would be MBTA data from 2026. With 90-day-old history this version is 2.1% too fast,
   just over our 2% limit (section 4).
2. **`transport_model()` was not run.** Each checkpoint-to-checkpoint interval got one speed, which is the fix
   recommended in Phase 2.1. The package's own split of the timetable inside an interval is not tested.
3. **"Real" CO₂ here means gtfs2emis with real times.** It is not measured fuel or exhaust. It shows the effect of
   travel times only.
4. **One city.** Everything uses MBTA buses in Boston.
5. **The 2025 results of the 5 development routes had been seen before.** The other 112 routes give the same T1
   result. After the clock correction, 2025 was scored a second time, with no change of rules or settings.
6. **Only data ages 0 and 90 days** were tested for CO₂.
7. **The 10–90% range** belongs to the correction model. The average-time versions have no range yet.
8. **The no-history model may still improve with more training.** It stopped at 1,941 trees, close to the fixed limit of
   2,000. We kept the limit, because the rules did not allow a change.

---

## 8. Next steps

1. Connect the models to the platform: average-time models for emissions, one speed per interval, and the 26% of
   intervals with no history filled by the no-history model.
2. Confirm the average-time versions once on 2026 MBTA data.

---

## 9. Files

**Code, in `src/ai1/phase2_2/`** (commands in the README):

| File | Content |
|---|---|
| `plans/` | The rules written before each test, and the locked choices with model hashes (`selection_2025_test_corrected.json`; first version: `selection_2025_test.json`) |
| `../mbta.py` | The clock correction and the check that stops on a shifted day |
| `prep.py`, `matrix.py`, `train.py`, `freeze.py`, `score.py`, `report.py` | Part 1, in this order |
| `average_time.py` | Part 2: average-time models and their comparison |
| `co2.py`, `co2_factors.R` | Part 3: emissions with gtfs2emis |

**Outputs, in `data/interim/ai1_phase2_2_clockfix/`** (local; the first version is in `ai1_phase2_2/`):

| File | Content |
|---|---|
| `run_resume/report.log`, `scores/` | Part 1 results |
| `../ai1_phase2_1_clockfix/corrected.log` | The repeated no-history test (T5) |
| `bias_fair.csv`, `bias_nohistory.csv` | Part 2 results. `bias_validation.csv`, in the folder of the first version, is the earlier unfair comparison; its script is not in the package |
| `co2_results.csv`, `co2_comparisons.csv` | Part 3 results |
| `models/`, `models_mean/` | Saved models: typical time and average time |

The comparison with the rolling median in Section 5.3 was added after the first CO₂ results, because the rolling median was
a stronger simple method there than the planned rolling average.
