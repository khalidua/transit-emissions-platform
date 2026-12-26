# AI 1: Experiment Results

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Pipeline:** AI 1, real-world bus travel times
**Author:** Omar Hazem
**Date:** 22 Dec 2026
**Full details:** `docs/A1_phase2_1_can_ai1_beat_the_median.md`

> **Correction, 26 Dec 2026.** MBTA's times for June – December 2024 are 5 hours ahead, which was found after this report was
> written. The numbers below were measured with the wrong hours in those months. **Use the corrected full-network results in
> `docs/A1_phase2_2_full_network_and_co2.md` (section 1.1) instead.** The no-history result (−30.5% vs the timetable) was
> repeated and did not change; the gain when planning ahead is smaller than shown here.

---

## 1. Summary

- The **historical median** of observed travel times is much better than the timetable. Most of the gain over the
  timetable comes from it.
- **AI 1 beats the median in every situation we tested:**
  - fresh history: −2.1% vs the rolling median;
  - history that is 3–6 months old: −5% to −14%;
  - routes with no history, where no median exists: −30.5% vs the timetable.
- Every AI 1 win reported here is statistically significant.

---

## 2. What AI 1 does

gtfs2emis takes bus speeds from the timetable. AI 1 predicts the **real travel time** between two timepoints, for a
given hour and day type. The platform turns these times into realistic speeds for the emissions calculation.

---

## 3. Set-up

| Item | Value |
|---|---|
| Data | MBTA observed arrival and departure times, 2022–2025 |
| Training | Jan 2022 – Jun 2024 |
| Validation (all choices made here) | Jul – Dec 2024 |
| Test | All of 2025 |
| Routes | Experiments A–C: 5 development routes (1, 28, 39, 66, 111), 3.1 million segment trips. Experiment D: 29 held-out routes, 3.4 million segment trips |
| Metric | Average absolute error per segment trip, in seconds (MAE). Lower is better |
| Significance | 95% bootstrap interval, resampling whole service days |

**Methods compared:**

| Method | What it is |
|---|---|
| Timetable | Scheduled travel time. This is what gtfs2emis uses today |
| Fixed median | Median observed time per segment, day type and hour, over the training period |
| Rolling median | The same median, but over the last 28 days before each date |
| AI 1 | LightGBM model on calendar, segment, road, weather and recent-behaviour features |
| AI 1 correction | LightGBM that learns the **correction** to the rolling median. Prediction = rolling median + correction |
| AI 1 no-history | LightGBM without segment identity or recent data, for routes with no history |

---

## 4. Results

### Experiment A: medians vs the timetable (2025, 5 routes)

| Method | MAE (s) | vs timetable |
|---|---|---|
| Timetable | 85.67 | — |
| Fixed median | 63.98 | −25.3% |
| Rolling median | 56.72 | −33.8% |

The medians are strong. The rolling median is the method AI 1 has to beat.

### Experiment B: AI 1 vs the rolling median on fresh data

| Method | MAE (s) | vs rolling median |
|---|---|---|
| Rolling median | 56.72 | — |
| AI 1 (direct) | 56.50 | −0.4%, not significant [−1.0, +0.2] |
| **AI 1 correction** | **55.51** | **−2.1%, significant [−2.7, −1.7]** |

- When AI 1 predicts the time directly, it only **ties** the rolling median.
- When AI 1 **corrects** the rolling median, it wins on **all 5 routes**, by 1.6–3.0%.
- The correction mainly learns two things: segments where the median is usually biased, and days such as public
  holidays, when last month's median is not representative.

### Experiment C: when the history is older (planning ahead)

At each data age, every method sees only observations at least that many days old. The AI 1 version was chosen on
validation before the test.

| Data age | Fixed median | Rolling median | **AI 1** | AI 1 vs rolling median | AI 1 vs best simple method |
|---|---|---|---|---|---|
| 0 days | 63.98 | 56.72 | **55.51** | −2.1% | −2.1% |
| 7 days | 63.98 | 57.73 | **56.46** | −2.2% | −2.2% |
| 30 days | 63.98 | 60.25 | **58.48** | −3.0% | −3.0% |
| 90 days | 63.98 | 65.99 | **60.62** | −8.1% | −5.3% |
| 180 days | 63.98 | 71.29 | **61.63** | −13.6% | −3.7% |

- The rolling median loses accuracy quickly. After about 3 months it is worse than the fixed median.
- AI 1 is the most accurate method at **every** data age. All intervals lie below zero.

### Experiment D: routes with no history (29 held-out routes, 2025)

These routes were never used for training or for any modelling choice.

| Scope | Timetable | Generic lookup | **AI 1 no-history** | vs timetable | vs generic lookup |
|---|---|---|---|---|---|
| 29 held-out routes | 102.02 | 79.81 | **70.96** | **−30.5%** | **−11.1%** |
| New segments on familiar routes | 158.88 | 158.47 | **123.16** | −22.5% | −22.3% |
| New routes (712, 713) | 141.51 | 135.26 | **127.70** | −9.8% | −5.6% |

- AI 1 beats the timetable on **28 of 29** routes and the generic lookup on **26 of 29**.
- A median cannot be used here at all.
- This matters in practice. In the platform run of 16 Dec 2026, **26% of intervals had no median** and fell back to the
  timetable.

### Experiment E: the gate from the design documents

A model is offered only if it is at least 10% better than the fixed median, at least 25% better than the timetable,
and better than the rolling median.

| Data age | vs fixed median (≥10%) | vs timetable (≥25%) | vs rolling median | Gate |
|---|---|---|---|---|
| 0 days | −13.2% ✓ | −35.2% ✓ | −2.1% ✓ | **Pass** |
| 7 days | −11.8% ✓ | −34.1% ✓ | −2.2% ✓ | **Pass** |
| 30–180 days | −3.7% to −8.6% ✗ | −28% to −32% ✓ | −3.0% to −13.6% ✓ | Fails only the 10% clause |

### Experiment F: the age of the history matters

Median built from different periods, scored on Oct–Dec 2025 (timetable MAE 95.69 s):

| Median built from | Age | MAE (s) | vs timetable |
|---|---|---|---|
| Jan – Mar 2024 | about 21 months | 71.37 | −25.4% |
| Apr – Jun 2025 | about 6 months | 62.16 | −35.0% |
| Jul – Sep 2025 | about 3 months | 60.03 | −37.3% |

A median built from old data loses about a third of its gain.

### Experiment G: why 8% of median speeds were clipped

- In the 16 Dec platform run, 23,578 segment rows were clipped. 23,573 of them were cut down to 80 km/h.
- **The cause is the timetable split, not the median.** These are very short links (median 180 m) that get only
  5–13 s, because MBTA stop times are rounded to the minute. 99.9% of them were already at 60 km/h or more in the
  timetable.
- **Fix:** give every link in a checkpoint interval one speed (interval distance ÷ predicted interval time). Clipped
  rows drop from 23,578 to **13**.

---

## 5. What the results mean for the platform

| Situation | Best speed source | Fallback |
|---|---|---|
| Fresh history | AI 1 correction | Rolling median |
| History months old | AI 1 | Fixed median |
| No history | AI 1 no-history | Timetable |

---

## 6. Limits

1. Experiments B, C and E use only the 5 development routes. They must be rerun on all routes.
2. The 2025 test year was also used in earlier checks. Experiment D is the cleanest result, because its routes were
   never used for modelling.
3. On fresh data the gain is small in absolute terms: about 1.2 s per segment trip. The no-history gain is about 31 s.
4. The no-history model predicts trips too fast on average (bias −24 s per segment trip).
5. The uncertainty ranges (10th–90th percentile) of the new models are not checked yet.
6. The effect on the CO₂ estimate is not measured yet.

---

## 7. Next steps

1. Rerun the correction model on all routes.
2. Check the uncertainty ranges and the bias of the no-history model.
3. In the platform, use AI 1 no-history for the 26% of intervals with no median, apply the one-speed-per-interval fix,
   build the median from 2025 history, and measure the change in CO₂.
