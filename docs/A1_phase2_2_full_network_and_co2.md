# AI Pipeline 1 — Phase 2.2: Full Network Test and Effect on CO₂

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Pipeline:** AI 1 — Real-world bus travel times
**Author:** Omar Hazem
**Date:** 25 Dec 2026
**Follows:** `docs/A1_phase2_1_can_ai1_beat_the_median.md` and `docs/A1_experiment_results.md`
**Code:** `src/ai1/phase2_2/`, tests in `tests/test_ai1_phase2_2.py` · **Outputs (local, gitignored):** `data/interim/ai1_phase2_2/`

---

## 1. Short answer

- **AI 1 meets its frozen targets on the full network.** On 117 routes and 18.3 million trips from 2025, its error is
  39.6% lower than the timetable and 13.2% lower than the fixed historical median.
- **Against the strongest simple method the gain is small:** 2.4% on fresh data, and 2–4% when the data is older.
- **AI 1 does not make the network's total CO₂ more accurate.** The timetable total is already within 1%.
- **AI 1 shows much better where the CO₂ is produced.** The error per road segment falls from 11.9% to 4.5% with
  history, and from 12.7% to 8.1% on routes with no history.
- **For CO₂, use the versions that predict the average time.** The current models predict the typical (median) time,
  which makes CO₂ too low.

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
| Test | All of 2025, 18.3 million segment trips, scored once |
| Model | LightGBM, same settings as Phase 2.1, no new tuning |

The rules were written before any 2025 trip was scored (`plan.json`). The choices and the model files were then locked
(`selection.json`).

**Changes from Phase 2.1:** a larger training sample, because there are now 2,151 segments, and no weather inputs,
because weather is unknown when planning and had almost no effect.

The **correction model** (rolling 28-day median + a learned correction) was the best method on validation at all five
data ages, so it is "AI 1" in this part.

### 3.2 Frozen targets

| Target | Compared with | Needed | Result | Met? |
|---|---|---|---|---|
| **T1** (main) | Fixed historical median | −10% | **−13.2%** [−13.7, −12.6] | Yes. Stretch (−15%) not met |
| T2 | Original plan's speed-factor median | −10% | −34.5% [−34.9, −34.1] | Yes, with stretch |
| T3 | Timetable | −25% | −39.6% [−39.9, −39.3] | Yes, with stretch |
| T4 | Trips inside the 10–90% range | 75–85% | 79.7% | Yes, with stretch |
| T5 | No history, vs timetable and generic lookup | Lower than both | −30.5% and −11.1% (Phase 2.1) | Yes, with stretch |
| T6 | Every reporting group | None worse than the timetable | None | Yes, with stretch |

Without the 5 development routes, T1 is also −13.2%, so the result does not depend on them.

### 3.3 Average error per segment trip, fresh data

| Method | Error (s) |
|---|---|
| Timetable | 94.9 |
| Fixed median | 66.0 |
| Rolling 28-day median | 58.7 |
| **AI 1** | **57.3** |

AI 1 beats the timetable and the fixed median on all 117 routes, and the rolling median on 115. The exceptions are
Silver Line route 742 (7.9% worse) and route 171 (2.5% worse).

### 3.4 When the data is older

| Data age | Strongest simple method (s) | AI 1 (s) | AI 1 gain | Phase 2.1, 5 routes |
|---|---|---|---|---|
| 0 days | 58.7 | 57.3 | −2.4% | −2.1% |
| 7 days | 59.9 | 58.3 | −2.7% | −2.2% |
| 30 days | 62.8 | 60.4 | −3.7% | −3.0% |
| 90 days | 66.0 | 64.2 | −2.8% | −5.3% |
| 180 days | 66.0 | 64.8 | −1.9% | −3.7% |

Every gain is statistically significant. **The planning gain is smaller than Phase 2.1 suggested, so these numbers
replace the 5-route ones.**

**The stricter gate in the design documents** also asks for 10% over the fixed median. AI 1 passes it for data up to
7 days old (−13.2% and −11.7%), but not at 30 days or more (−8.4% to −1.9%).

---

## 4. Part 2: typical time or average time?

The correction model predicts trips **13.4 s too fast** on average in 2025. This is expected from a median model.

**Example.** Four trips take 4, 4, 4 and 12 minutes. The typical (median) time is 4 minutes, but the average is 6.
The median is best for one trip. The average is what totals such as CO₂ depend on.

We therefore trained versions that predict the **average** (squared error instead of absolute error), using 2024 data
only. The measure is the error in total time per route, day type, hour and month.

| Method | History, 0 days | History, 90 days | No history |
|---|---|---|---|
| Timetable | 7.7% | 7.7% | **7.1%** |
| Rolling 28-day average | **3.3%** | **6.6%** | — |
| AI 1, typical time (current) | 5.1% | 8.3% | 13.3% |
| AI 1, average time (new) | **3.3%** | **6.6%** | 9.4% |

*History: Oct – Dec 2024. No history: the 29 held-out routes, Jul – Dec 2024.*

- **With history,** the new version fixes the problem, but the simple rolling average is just as good on total time.
- **With no history,** the timetable has the best route totals. Per road segment, however, its error is 26.1%, against
  16.4% for the new AI 1. It gives too little time mid-route and too much on the last segment.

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
| **History, 0 days** | Network total | −0.8% | −0.5% | +0.5% |
| | Route and hour | 4.0% | 2.3% | **2.2%** |
| | Road segment | 11.9% | 4.7% | **4.5%** |
| **History, 90 days** | Network total | −0.8% | −0.1% | −0.1% |
| | Route and hour | 4.0% | 3.4% | **3.3%** |
| | Road segment | 11.9% | **5.8%** | **5.8%** |
| **No history** | Network total | +0.8% | −0.8% | −0.8% |
| | Route and hour | **3.9%** | 5.5% | 4.3% |
| | Road segment | 12.7% | 9.8% | **8.1%** |

*Best simple method: rolling median at 0 days, rolling average at 90 days, generic lookup with no history.*

### 5.3 Is the difference real?

| AI 1 (average time) against | Route and hour | Road segment |
|---|---|---|
| Timetable, 0 days | −44.2% [−47.2, −41.1] | −62.4% [−64.1, −60.6] |
| Rolling median, 0 days | −3.7% [−6.4, −0.9] | −5.7% [−7.0, −4.4] |
| Timetable, 90 days | −16.8% [−21.4, −12.2] | −50.7% [−53.1, −48.2] |
| Rolling average, 90 days | −2.0% [−5.5, +1.5], no clear difference | +0.6% [−1.1, +2.2], no clear difference |
| Timetable, no history | +9.9% [−2.3, +24.0], no clear difference | **−36.0% [−41.1, −29.3]** |
| Generic lookup, no history | −22.1% [−31.5, −12.4] | −16.8% [−22.2, −11.3] |

With no history, AI 1 is better than the timetable per road segment on 27 of the 29 routes.

### 5.4 What we learn

- **The network total barely changes.** The timetable's errors cancel out. It puts about 18–20% too much CO₂ on last
  segments and 4–5% too little on the rest of the route.
- **AI 1 mostly fixes the location of the emissions.** This matters for maps, bus lanes and exposure of people near
  the road.
- **The current no-history model should not be used for CO₂.** Its total is 4.2% too low, and its route totals are
  worse than the timetable's (5.8% against 3.9%).
- **NOx and PM2.5 show the same pattern.** Per road segment with fresh data, the NOx error falls from 19.0% to 7.0%
  and the PM2.5 error from 14.0% to 5.1%.

---

## 6. What the platform should use

| Situation | For CO₂ and other emissions | For the travel time of one trip |
|---|---|---|
| Fresh history | AI 1, average time (fallback: rolling median) | AI 1, correction model |
| History about 3 months old | Rolling 28-day average. AI 1 adds nothing clear | AI 1, correction model |
| No history | AI 1, average time | AI 1, no-history model |
| Only the network total is needed | The timetable is enough | — |

**For the presentation:**
> "AI 1 predicts bus travel times with about 40% less error than the timetable. It does not change the network's total CO₂ much,
> but it shows where and when the emissions happen far more accurately, even on routes with no recorded history."

---

## 7. Limits

1. **The average-time versions have not had a final test.** They were chosen on 2024 data. The 2025 test year is
   already used, so the clean check would be MBTA data from 2026.
2. **`transport_model()` was not run.** Each checkpoint-to-checkpoint interval got one speed, which is the fix
   recommended in Phase 2.1. The package's own split of the timetable inside an interval is not tested.
3. **"Real" CO₂ here means gtfs2emis with real times.** It is not measured fuel or exhaust. It shows the effect of
   travel times only.
4. **One city.** Everything uses MBTA buses in Boston.
5. **The 2025 results of the 5 development routes had been seen before.** The other 112 routes give the same T1 result.
6. **Only data ages 0 and 90 days** were tested for CO₂.
7. **The 10–90% range** belongs to the correction model. The average-time versions have no range yet.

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
| `plans/` | The rules written before each test, and the locked choices with model hashes (`selection_2025_test.json`) |
| `prep.py`, `matrix.py`, `train.py`, `freeze.py`, `score.py`, `report.py` | Part 1, in this order |
| `average_time.py` | Part 2: average-time models and their comparison |
| `co2.py`, `co2_factors.R` | Part 3: emissions with gtfs2emis |

**Outputs, in `data/interim/ai1_phase2_2/`** (local):

| File | Content |
|---|---|
| `test_summary.csv`, `test_groups_age0.csv` | Part 1 results |
| `bias_fair.csv`, `bias_nohistory.csv` | Part 2 results. `bias_validation.csv` is the first, unfair comparison; its script is not in the package |
| `co2_results.csv`, `co2_comparisons.csv`, `co2_extra.csv` | Part 3 results |
| `models/`, `models_mean/` | Saved models: typical time and average time |

The comparison with the rolling median in Section 5.3 was added after the first CO₂ results, because the rolling median was
a stronger simple method there than the planned rolling average.
