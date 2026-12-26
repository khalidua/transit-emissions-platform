# AI 1 Report: How It Works and What We Did

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Component:** AI 1, real-world bus travel times
**Author:** Omar Hazem
**Date:** 26 Dec 2026

---

## 1. In short

- **What it does:** AI 1 predicts how long a bus really takes between two checkpoints. The platform can then use real
  speeds instead of timetable speeds when it calculates emissions.
- **Accuracy:** on 18.3 million trips from 2025, its error is **40.1% lower than the timetable's**.
- **Against a simple method:** it is only **2.2% better** than the median of the last 28 days. This gain is real but small.
- **Routes with no past data:** it is **30.5% better** than the timetable. A median cannot be calculated there at all.
- **CO₂:** AI 1 does not change the total for the whole network much. It shows far better **where** the CO₂ is produced:
  the error per road segment falls from 11.8% to 4.4%.
- **Status:** built and tested. It is not connected to the platform yet.

---

## 2. The problem

The R package gtfs2emis calculates emissions from distance and speed. It takes the speed from the timetable, and the
timetable is wrong in two ways:

| Part of the route | Timetable speed | Real speed | What happens |
|---|---|---|---|
| Middle of the route | 19.9 km/h | 18.0 km/h | Buses are about 10% slower than planned |
| Last segment | 14.2 km/h | 20.7 km/h | The timetable has spare time here, so buses are faster than planned |

*All MBTA bus routes, 2022–2025.*

Over a whole route the two errors partly cancel. On each road segment they do not, so the emissions appear in the wrong
places.

---

## 3. How AI 1 works

### 3.1 The steps

1. Take one bus trip between two checkpoints, for example Hynes to Massachusetts Avenue, on a weekday at 8 am.
2. Look up what is known about it: segment, hour, day, distance, scheduled time, road type and recent trips.
3. AI 1 predicts the real travel time in seconds.
4. Speed = distance ÷ predicted time.
5. gtfs2emis uses this speed to calculate CO₂, NOx and PM2.5.

### 3.2 The data

| Data | Source | Used for |
|---|---|---|
| Real arrival and departure times, 2022–2025 | MBTA (Boston) | What AI 1 learns from |
| Timetables, 424 versions | MBTA GTFS archive | Scheduled times and distances |
| Road information | OpenStreetMap | Road type, traffic signals, crossings |
| Weather | Logan airport reports | Tested, then left out because it added almost nothing |
| Holidays and school days | Public calendars | Unusual days |

After cleaning, the table has **84.1 million rows** and 157 routes. One row is one bus trip between two checkpoints.

### 3.3 The model

AI 1 uses **LightGBM**. It builds many small decision trees, one after another, and each new tree corrects the mistakes of
the earlier ones. The main model has 1,100 trees and 47 inputs. The inputs about **recent trips** matter most.

### 3.4 The versions

| Version | When it is used | How it predicts |
|---|---|---|
| **Correction model** (main) | Recent data, up to about 7 days old | Median of the last 28 days + a learned correction |
| **Blend** | Data 30 days old or more | 80–90% direct prediction + 10–20% median |
| **No-history model** | Routes with no past data | Scheduled time, distance, hour and road information |
| **Average-time model** | CO₂ and other emissions | Predicts the average time instead of the typical time |

**Example with made-up numbers.** The median of the last 28 days is 300 seconds. The day is a public holiday with less
traffic, so AI 1 learns a correction of −20 seconds. The prediction is 280 seconds.

**Why CO₂ needs its own version.** Four trips take 4, 4, 4 and 12 minutes. The typical time is 4 minutes, but the average
is 6. Total CO₂ depends on the average.

The main model also gives a **range** (10th to 90th percentile), which should contain about 80% of real trips.

---

## 4. How we tested it fairly

| Step | Data |
|---|---|
| Training | January 2022 – June 2024 |
| Validation (all choices) | July – December 2024 |
| Final test | All of 2025 |
| No-history test | 29 routes that were kept out of training completely |

- **The targets were fixed on 4 December 2026**, before the main models were trained.
- **The error** is the average difference between predicted and real time, in seconds per segment trip. Lower is better.
- **We compared AI 1 with simple methods**, not only with the timetable:
  - **Fixed median:** the typical time for that segment, day type and hour in the training years.
  - **28-day median:** the same, using only the last 28 days.
  - **Generic lookup:** a simple rule for routes with no history.
- **Every gain was checked for luck** by resampling whole days, or whole routes for CO₂.

---

## 5. What we did, step by step

| Date (2026) | Phase | What we did | Result |
|---|---|---|---|
| 20 Nov | 1.0 | Checked if the MBTA data is good enough | GO: 93% of rows have real times and 96.6% match the timetable |
| 1 Dec | 1.1 | Built the table of segments, distances and speeds | 84.1 million rows |
| 2 Dec | Proof of concept | First model on 5 routes | 27% better than the timetable, 2.4% better than the fixed median |
| 4 Dec | 1.2 | Added calendar, weather, road and recent-trip inputs | Recent trips gave almost all of the gain |
| 4 Dec | 2.0 | Fixed the targets and kept 29 routes hidden | Rules locked before the main training |
| 21 Dec | 2.1 | Compared AI 1 with stronger simple methods | A direct model only ties the 28-day median, so we built the correction model |
| 25 Dec | 2.2 | Trained and tested on the full network, and measured CO₂ | Targets met |
| 26 Dec | Correction | Found and fixed a clock error, then trained and tested again | Targets still met |

The results of the proof of concept and Phases 1.2 and 2.1 come from before the clock correction. Use the numbers in
sections 6 and 7.

### The clock error

MBTA's files show times **5 hours ahead** from June to December 2024. A 5:06 bus is written as 10:06. Travel times are
right, but the hour is wrong. We corrected the data, retrained all the models of Phase 2.2 and repeated its tests with the
same rules. The conclusions did not change. The code now stops if a day's clock looks wrong.

---

## 6. Results: travel times

### 6.1 Full network, 2025, fresh data (117 routes, 18.3 million trips)

| Method | Average error | AI 1 compared with it |
|---|---|---|
| Timetable | 94.9 s | **40.1% better** |
| Fixed median | 65.9 s | **13.8% better** |
| 28-day median | 58.1 s | **2.2% better** |
| **AI 1** | **56.9 s** | — |

AI 1 beats the timetable and the fixed median on all 117 routes, and the 28-day median on 112.

### 6.2 When the data is older

| Age of the data | Best simple method | AI 1 | AI 1 gain |
|---|---|---|---|
| 0 days | 58.1 s | 56.9 s | 2.2% |
| 7 days | 58.9 s | 57.5 s | 2.4% |
| 30 days | 60.3 s | 58.8 s | 2.4% |
| 90 days | 61.3 s | 60.5 s | 1.3% |
| 180 days | 62.6 s | 61.4 s | 2.0% |

*The best simple method is the 28-day median at 0 and 7 days, and the median of the last 365 days after that.*

### 6.3 Routes with no history (29 hidden routes, 3.4 million trips)

| Method | Average error |
|---|---|
| Timetable | 102.0 s |
| Generic lookup | 79.8 s |
| **AI 1** | **70.9 s** (30.5% better than the timetable, 11.1% better than the lookup) |

AI 1 beats the timetable on 28 of the 29 routes.

### 6.4 The targets

| Target | Needed | Result | Met? |
|---|---|---|---|
| T1 (main): better than the fixed median | 10% | 13.8% | Yes (the harder 15% goal is not met) |
| T2: better than the original plan's median of speed factors | 10% | 35.0% | Yes |
| T3: better than the timetable | 25% | 40.1% | Yes |
| T4: real trips inside the predicted range | 75–85% | 79.0% | Yes |
| T5: no history, better than the timetable and the lookup | Better than both | 30.5% and 11.1% | Yes |
| T6: no group of trips worse than the timetable | None | None | Yes |

---

## 7. Results: CO₂

We calculated CO₂ for the same trips several times with the gtfs2emis 0.2.0 emission factors: with timetable times, with
simple methods, with AI 1 and with the real times. The closer a method is to the real times, the better.

**Error in where the CO₂ is produced (per road segment):**

| Situation | Timetable | Best simple method | AI 1 (average-time) |
|---|---|---|---|
| Fresh data | 11.8% | 4.7% | **4.4%** |
| Data 90 days old | 11.8% | 5.8% | **5.3%** |
| No history | 12.7% | 9.4% | **7.6%** |

**Error in the total for the whole network:**

| Situation | Timetable | AI 1 (average-time) |
|---|---|---|
| Fresh data | −0.8% | +0.4% |
| Data 90 days old | −0.8% | −0.1% |
| No history | +0.8% | −0.2% |

- **For the total only, the timetable is good enough**, because its errors cancel out.
- **For maps, routes and streets, AI 1 is much better.** The timetable puts about 18–20% too much CO₂ on last segments and
  4–5% too little on the rest of the route.
- **NOx and PM2.5 show the same pattern.** With fresh data, the NOx error per segment falls from 19.0% to 6.9%, and the
  PM2.5 error from 13.9% to 5.0%.

---

## 8. Limits to state openly

1. **The gain over a good simple method is small**, about 1–2.5%. Most of the improvement over the timetable comes from
   using real data.
2. **One city.** Everything was trained and tested on MBTA buses in Boston.
3. **CO₂ is calculated, not measured.** There is no real fuel or exhaust data in this test.
4. **The CO₂ results use 2024 trips.** They were not confirmed on unused data, such as 2026.
5. **The main model predicts trips about 15 seconds too fast on average.** This is why CO₂ uses the average-time version.
6. **The average-time version just missed one of our own rules.** With data 90 days old it is 2.1% too fast, and our limit
   was 2%. The rule picks a scaled version of the main model instead. A close variant of it gives almost the same CO₂
   errors (4.5% and 5.3%).
7. **2025 was scored twice**, before and after the clock correction. No setting or rule was changed in between.

---

## 9. Status and next steps

| Item | Status |
|---|---|
| Data, models and tests | Done |
| Code, tests and reports on GitHub (branch `pipeline_1`) | Done |
| Trained models | On Omar's laptop only (`data/` is not on GitHub) |
| Demo: timetable, AI 1 and real times on 30 July 2025 | Planned |
| Connection to the platform | Not started |
| Final check on 2026 MBTA data | Not started |

**For the connection, we recommend:**
- the average-time model for emissions, and the main model for travel times;
- the no-history model where there is no past data. In the platform run of 16 December 2026, 26% of the checkpoint intervals
  had none and used the timetable;
- one speed for each checkpoint interval (distance ÷ predicted time). In our check this cut the rows that hit a speed limit
  from 23,578 to 13.

---

## 10. Where to find everything

All of it is on GitHub in the branch `pipeline_1`:

| File | Content |
|---|---|
| `docs/A1_phase2_2_full_network_and_co2.md` | **The final results in full detail** |
| `docs/A1_phase1.md`, `docs/A1_phase1_1.md`, `docs/A1_phase1_2.md` | Data checks, segment table and inputs |
| `docs/A1_poc.md` | Proof of concept |
| `docs/A1_phase2_0_success_criteria.md` | The locked targets and rules |
| `docs/A1_phase2_1_can_ai1_beat_the_median.md` | Comparison with stronger simple methods (before the clock correction) |
| `src/ai1/` | The code |
| `tests/` | The tests (51 for AI 1, all passing) |
| `README.md` | The commands to run everything |
