# AI Pipeline 1 — Phase 1.0 Report: MBTA Data Checks and the Timetable vs. Real-Speed Problem

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24DSAI)
**Pipeline:** AI 1 — Real-world bus speed model
**Phase:** 1.0 — Data go/no-go checks (planned 19–28 Nov 2026)
**Author:** Omar Hazem
**Date:** 20 Nov 2026 (revision 2)
**Notebooks:**
- `notebooks/phase-1-0.ipynb` — data checks, run on Kaggle (source: `notebooks/ai1_phase1_0_checks.ipynb`)
- `notebooks/ai1_timetable_vs_real_speed.ipynb` — detailed analysis of timetable vs. real speed, with charts

> **Revision note.** The first version of this report concluded from route-level medians that "the timetable is right
> on average". A detailed analysis (section 6) showed that this was an artifact: mid-route segments are driven
> *slower* than the timetable, the last segment of each trip contains schedule padding and is driven much *faster*,
> and the two cancel out in route averages. Sections 1, 6, 7 and 8 reflect the corrected picture.

---

## 1. Summary

**Verdict: GO.** The MBTA bus arrival/departure records are complete, consistent, and link almost perfectly to the
GTFS timetable. Real bus speeds differ from timetable speeds **systematically**, and a simple lookup of past travel
times already predicts them better than the timetable on years it never saw.

| Go criterion | Result | Met? |
|---|---|---|
| Actual times cover most trips | 93.0% of rows, 82.2% of complete trips, stable over 4 years | ✅ |
| Data links to the GTFS timetable | 96.6% of rows matched at the exact scheduled time | ✅ |
| Real times differ meaningfully from the timetable | Mid-route: buses 8% slower than scheduled on average (2022–2025); in March 2024, 11.7 km/h actual vs 13.5 km/h timetable. Last segment: timetable implies 7.8 km/h, buses drive 13.4 km/h | ✅ |
| The difference is predictable | Historical travel times beat the timetable by 12–33% on unseen years | ✅ |

**The timetable vs. real-speed problem in one paragraph.** The timetable (GTFS), which gtfs2emis uses for speeds, is
wrong in two opposite directions. Between the first and the last-but-one timepoint, buses fall behind schedule: the
median bus is about 3 minutes late mid-route, and in March 2024 the timetable implied 13.5 km/h mid-route where
buses drove 11.7 km/h. The last segment
of each trip contains **padding** (recovery time): on route 1 inbound the timetable implies 2.6 km/h — walking pace —
where buses actually drive about 24 km/h. Averaged over a whole route these two errors cancel, so the timetable looks
right, but every individual speed gtfs2emis uses is off. On top of that, MBTA **revises timetables** several times a
year, which changes the timetable speed even when real speeds barely change.

**Consequences for AI 1:**
1. Predict **actual travel time / speed**, not the ratio to the timetable.
2. Treat the **last segment** of each trip separately (padding).
3. Down-weight **1-minute segments** (minute rounding).
4. Expect a ceiling for simple lookups; weather, recent behaviour and calendar features are needed to go beyond it.
5. Handle **Silver Line** routes separately (poor coverage).

---

## 2. Background

### 2.1 Why AI 1 exists
The platform estimates bus emissions with the R package gtfs2emis:

> emissions = distance × emission factor

The emission factor depends strongly on **speed**. gtfs2emis takes speed from the **timetable** (distance ÷ scheduled
time). If real buses drive at different speeds, the emission factor — and the emissions — are wrong. Emission factors
rise steeply at low speeds, so errors in either direction distort the result. AI 1 predicts real-world speeds so
gtfs2emis can use them instead of timetable speeds.

### 2.2 Why Phase 1.0 exists
Building AI 1 takes months. Phase 1.0 is a short gate that checks the training data is good enough before that work
starts. The implementation plan's rule: *Go if actual times cover most trips and differ from the timetable by a
meaningful amount at least at some hours.*

### 2.3 Key terms

| Term | Meaning |
|---|---|
| **Timepoint** | A key stop where MBTA records times (about 7–11 per trip). Other stops are not recorded. |
| **Segment** | The road between two consecutive timepoints of the same trip. |
| **Last segment** | The segment that ends at the trip's final timepoint (Endpoint). |
| **Mid-route segments** | All other segments. |
| **Speed factor** | Real speed ÷ timetable speed = scheduled run time ÷ actual run time. 1 = on timetable, < 1 = slower, > 1 = faster. |
| **Time-weighted factor** | Total scheduled time ÷ total actual time over many segments: the factor of the *average speed*. Preferred over the median because it weights long segments more. |
| **Delay** | Actual departure − scheduled departure at a timepoint (positive = late). |
| **Padding** | Extra time the timetable adds before the end of a trip so late buses can still finish on time. |
| **Coverage** | Share of records that have an actual (observed) time. |
| **Baseline B0** | The timetable itself — what gtfs2emis uses today. AI 1 must beat it. |
| **MAE** | Mean absolute error: the average size of the error, ignoring its sign. |

---

## 3. Data

| Dataset | Source | Coverage | Role |
|---|---|---|---|
| MBTA Bus Arrival Departure Times | MBTA Open Data Portal (one zip per year) | Jan 2022 – Dec 2025, 48 monthly CSVs, 110.7 M rows | Actual times — the training target |
| MBTA GTFS archive feed `20240313` | `cdn.mbtace.com/archive/20240313.zip` | Valid 13–14 Mar 2024 | Timetable match (check 3); stop locations for speeds in km/h (6.3) |

**What the MBTA data dictionary says** (from the dataset's item page):
- `scheduled`: the time the trip was scheduled to **depart** the timepoint.
- `actual`: the time the trip actually **departed** the timepoint.
- `service_date`: service days run from about 02:00 to 01:59 the next day.

**What we established from the data itself:**
- Times are stored on the dummy date 1900-01-01 (1900-01-02 after midnight). Despite the `Z` suffix they are **local
  Boston time**, not UTC (proved in check 3).
- Scheduled times are always **whole minutes**; actual times have seconds.
- `stop_id` is the GTFS `stop_id`. `route_id` is the GTFS `route_id` without leading zeros (`01` → `1`), except
  Silver Line and CT routes, which use the GTFS short name (`SL1` → `741`).
- `half_trip_id` is **not** the GTFS `trip_id`, so rows are matched to GTFS by route + direction + stop + scheduled time.
- Direction: `Outbound` = GTFS `direction_id` 0, `Inbound` = 1.
- The time format differs between years (`1900-01-01 06:05:00.000` in 2022, `1900-01-01T06:05:00Z` later); both are parsed.

---

## 4. Method

**Phase 1.0 checks** (`phase-1-0.ipynb`, all routes, all 48 months, processed one month at a time):

| # | Check | How |
|---|---|---|
| 1 | Schema | Compare every file's header with the expected 13 columns. |
| 2 | Coverage | Per route and month: share of rows with an actual time, and share of trips with an actual time at every timepoint. |
| 3 | GTFS match | For 13 Mar 2024, look up each row in the GTFS feed valid that day (only trips running that day). A row matches if a trip serves the same route, direction and stop at exactly the scheduled time. Repeat with times shifted ±4 h to test the time zone. |
| 4 | Scheduled vs. actual | Segments of 5 sample routes (1, 28, 39, 66, 111): scheduled and actual run times and the speed factor. |

**Detailed analysis** (`ai1_timetable_vs_real_speed.ipynb`, the 5 routes, 2022–2025): 13.4 M segments with actual
times, of which 13.1 M (98.2%) pass a loose sanity filter (factor 0.2–5); 1.4 M complete trips. It looks at one trip,
delay along the trip, the last segment, speeds in km/h (straight-line distance between timepoint stops from GTFS),
segment-level patterns, time of day, timetable revisions, minute rounding, and an out-of-time prediction test.

---

## 5. Results of the data checks

### 5.1 Check 1 — Schema
All 48 monthly files (Jan 2022 – Dec 2025) have the same 13 columns: 110,683,890 rows in total.
✅ One reading routine works for all years.

### 5.2 Check 2 — Coverage of actual times

| Measure | Result |
|---|---|
| Rows with an actual time | **93.0%** |
| Trips with an actual time at every timepoint | **82.2%** |
| Worst month | June 2023 — 89.5% of rows |
| Median route | 95.2% of rows |
| Routes below 80% | 10 of 158 |

![Coverage of actual times by month](figures/phase1_0_coverage_by_month.png)

Coverage is flat over the four years, with a step up in January 2025, when MBTA changed how it records this dataset
(`scheduled_headway` went from ~50% to 97% filled).

**Lowest-coverage routes:**

| Route | Months present | Rows | Row coverage | Complete-trip coverage | Note |
|---|---|---|---|---|---|
| 600 | 16 | 5,880 | 4.7% | 1.0% | Special / tiny |
| rad | 9 | 1,046 | 29.6% | 29.3% | Special / tiny |
| 746_ | 48 | 534,319 | 43.2% | 20.6% | Silver Line |
| SL2 | 48 | 1,320,509 | 69.3% | 41.4% | Silver Line |
| 8007 | 4 | 26,953 | 71.7% | 39.1% | Special / tiny |
| SL1 | 48 | 2,861,532 | 74.4% | 37.2% | Silver Line |
| 171 | 48 | 17,532 | 75.0% | 18.5% | Low-frequency |
| 553 | 48 | 178,880 | 76.4% | 23.5% | |
| 7001 | 5 | 924 | 76.5% | 61.7% | Special / tiny |
| 743 | 40 | 2,610,527 | 78.0% | 30.2% | Silver Line (SL3) |

✅ Coverage is very good overall. The Silver Line is the weak spot; part of it runs in a tunnel, which may block vehicle
location tracking (possible explanation, not verified).

### 5.3 Check 3 — Match to the GTFS timetable (13 Mar 2024)

| Test | Result |
|---|---|
| Rows / trips that day | 83,458 / 11,903 |
| `stop_id` found in GTFS `stops.txt` | **97.9%** |
| `route_id` mapped to a GTFS route | **99.4%** (unmapped: 191, 192, 193, 194, 746_) |
| Row matches a GTFS trip at the exact scheduled time | **96.6%** |
| Same test, times shifted −4 h / +4 h | 5.9% / 5.8% |

If the times were UTC, shifting them by the Boston offset would improve the match; instead it collapses to about 6%,
which proves the times are **local Boston time**. The scheduled times in this dataset *are* the GTFS timetable, so
everything in section 6 applies directly to the speeds gtfs2emis uses.

✅ Every recorded passage can be placed on the GTFS map and given a distance.

### 5.4 Check 4 — First look at scheduled vs. actual (route-level)

| Route | Segments | Median factor | Segments off by > 10% | Timetable MAE per segment | Mean scheduled run time |
|---|---|---|---|---|---|
| 1 | 2,022,107 | 0.95 | 77.0% | 78 s | 263 s |
| 28 | 2,611,203 | 0.98 | 79.9% | 79 s | 244 s |
| 39 | 2,155,423 | 1.00 | 78.5% | 68 s | 224 s |
| 66 | 2,195,776 | 0.97 | 76.9% | 113 s | 348 s |
| 111 | 4,156,563 | 1.00 | 82.0% | 62 s | 171 s |

![Speed factor by hour, all segments](figures/phase1_0_speed_factor_by_hour.png)

Route-level medians are close to 1 and the per-trip spread is wide. **This view is misleading**: it mixes mid-route
segments with padded last segments. Section 6 separates them.

---

## 6. The timetable vs. real-speed problem in detail

All results in this section come from `notebooks/ai1_timetable_vs_real_speed.ipynb` (5 routes, 2022–2025).

### 6.1 One trip, step by step
Route 1 inbound, Wednesday 13 March 2024, departing Harvard (hhgat) at 07:56.

![One trip](figures/tvr_01_one_trip.png)

| Timepoint | Scheduled | Delay at departure | Scheduled run | Actual run | Factor |
|---|---|---|---|---|---|
| hhgat (start) | 07:56 | +27 s | | | |
| maput | 07:58 | +43 s | 120 s | 136 s | 0.88 |
| cntsq | 08:01 | +145 s | 180 s | 282 s | 0.64 |
| mit | 08:05 | +210 s | 240 s | 305 s | 0.79 |
| hynes | 08:08 | +455 s | 180 s | 425 s | 0.42 |
| masta | 08:13 | +415 s | 300 s | 260 s | 1.15 |
| Wasma | 08:17 | +459 s | 240 s | 284 s | 0.85 |
| Melwa | 08:24 | +486 s | 420 s | 447 s | 0.94 |
| nubn (end) | 08:31 | +132 s | **420 s** | **66 s** | **6.36** |

The bus loses about 8 minutes over the mid-route segments. The last segment is scheduled at 7 minutes but takes about
1 minute, so the trip ends only 2 minutes late. The timetable's average speed over the whole trip looks plausible; its
speed on every single segment is wrong.

### 6.2 Delay builds up along the trip
Median delay at each timepoint (inbound trips, most common number of timepoints per route):

![Delay profile](figures/tvr_02_delay_profile.png)

| Timepoint type | Median delay | Late by > 1 min | Early by > 1 min |
|---|---|---|---|
| Start | +64 s | 50.9% | 7.3% |
| Mid-route | +175 s | 67.2% | 15.4% |
| End | +98 s | 53.8% | 33.1% |

On every route the delay grows along the trip and drops at the last timepoint; a third of trips even arrive more than
a minute early at the end. This is the signature of padding.

### 6.3 The last segment is padded — confirmed with speeds in km/h

![Factor distribution, last vs. mid-route](figures/tvr_03_last_vs_mid_hist.png)

| Part of the trip | Segments | Share of scheduled time | Median factor | Time-weighted factor | Mean scheduled | Mean actual |
|---|---|---|---|---|---|---|
| Mid-route | 11,845,264 | 84.8% | 0.945 | **0.921** | 224 s | 243 s |
| Last segment | 1,295,808 | 15.2% | 1.714 | **1.523** | 366 s | 240 s |

Using stop locations from GTFS, times become speeds (straight-line distance between timepoint stops; real road
distance is longer, so all speeds are underestimates, but timetable and actual use the same distance):

![Speeds in km/h](figures/tvr_03b_speeds_kmh.png)

| March 2024, 5 routes | Timetable speed | Actual speed |
|---|---|---|
| Mid-route segments | 13.5 km/h | **11.7 km/h** |
| Last segment | **7.8 km/h** | 13.4 km/h |

**Last segment of each route (medians):**

| Route, direction | Segment | Scheduled | Actual | Timetable km/h | Actual km/h |
|---|---|---|---|---|---|
| 1 Inbound | Melwa → nubn | 7.0 min | 0.8 min | **2.6** | 24.0 |
| 1 Outbound | maput → hhgat | 6.0 min | 1.1 min | 5.0 | 27.5 |
| 111 Inbound | cacom → hayms | 4.0 min | 1.5 min | 6.2 | 16.9 |
| 111 Outbound | garfi → woodc | 4.0 min | 2.5 min | 16.3 | 26.3 |
| 28 Inbound | roxbs → rugg | 6.0 min | 3.1 min | 6.6 | 12.6 |
| 28 Outbound | wellh → matpn | 10.0 min | 7.9 min | 8.3 | 10.5 |
| 39 Inbound | copst → bbsta | 3.0 min | 2.4 min | 7.4 | 9.2 |
| 39 Outbound | jpctr → fhill | 5.0 min | 3.6 min | 13.5 | 19.0 |
| 66 Inbound | roxbs → nubn | 11.0 min | 3.8 min | 5.2 | 15.1 |
| 66 Outbound | nhvws → harsq | 14.0 min | 8.7 min | 6.6 | 10.6 |

No bus drives 2.6 km/h; that scheduled time is padding. Because GTFS holds the same scheduled times, **gtfs2emis
assumes walking-pace speeds on the last segment** of these trips, and **too-high speeds mid-route**.

*Caveat:* padding is inferred from the data (implausibly slow timetable speeds, delay pattern) and not confirmed by
MBTA. The data dictionary defines `actual` as a departure time; at the Endpoint, where a trip ends, it appears to
behave like an arrival time.

### 6.4 Route averages hide the problem

![Route averages split](figures/tvr_04_route_average_split.png)

| Route | All segments | Mid-route only | Last segment only |
|---|---|---|---|
| 1 | 0.936 | **0.910** | **2.162** |
| 28 | 0.997 | **0.934** | **1.399** |
| 39 | 0.964 | **0.934** | **1.236** |
| 66 | 0.989 | **0.894** | **1.639** |
| 111 | 1.000 | **0.939** | **1.614** |

*(time-weighted factor, 2022–2025)*

Over all segments the factor is close to 1 — this is what section 5.4 showed. Split up, every route is 6–11% slower
than the timetable mid-route and 24–116% faster on the last segment.

### 6.5 Some segments are always slow, others always fast

![Route 1 segments](figures/tvr_05_route1_segments.png)

Share of segments (weekdays 2024, 5 routes) whose **median** factor is:

| Part | Segments | Consistently > 10% slower | Within ±10% | Consistently > 10% faster |
|---|---|---|---|---|
| Mid-route | 80 | **42.5%** | 45.0% | 12.5% |
| Last segment | 12 | 0% | 0% | **100%** |

If the differences were random, every segment's median would sit near 1. Instead, specific segments are reliably slow
or fast — a pattern a model can learn per segment.

### 6.6 Time of day and day of week

![Hour and day type](figures/tvr_06_hour_daytype.png)

Weekday 2024, mid-route, time-weighted factor:

| Route | Early 5–6 | AM peak 7–9 | Midday 10–14 | PM peak 15–18 | Evening/night |
|---|---|---|---|---|---|
| 1 | 0.871 | **0.831** | 0.878 | 0.864 | 0.889 |
| 28 | 0.912 | **0.835** | 0.872 | 0.847 | 0.877 |
| 39 | 0.990 | **0.879** | 0.914 | 0.888 | 0.922 |
| 66 | 0.882 | 0.887 | 0.925 | 0.917 | 0.939 |
| 111 | 0.937 | 0.942 | 0.945 | **0.909** | 0.920 |

On weekdays, buses are slower than the timetable at every hour, most in the AM peak (up to 17% slower on routes 1 and
28). Weekend timetables behave differently (route 1 on Sundays is faster than scheduled), so day type is needed as a
feature.

### 6.7 Timetable revisions change the picture over time

![Years and timetable revisions](figures/tvr_07_years.png)

Weekday mid-route time-weighted factor by year:

| Route | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|
| 1 | 0.849 | 0.842 | 0.876 | 1.001 |
| 28 | 0.994 | 0.889 | 0.867 | 0.945 |
| 39 | 0.956 | 0.936 | 0.913 | 0.919 |
| 66 | 0.847 | 0.834 | 0.923 | 0.935 |
| 111 | 0.913 | 0.947 | 0.927 | 0.979 |

Months where the average scheduled weekday trip time (start → last mid-route timepoint) changed by more than 1.5 min:

| Route | Month | Scheduled after (min) | Change (min) | Actual that month (min) |
|---|---|---|---|---|
| 1 | 2022-03 | 27.3 | +2.5 | 32.1 |
| 1 | 2024-08 | 30.7 | +1.8 | 36.7 |
| 1 | 2024-09 | 36.4 | **+5.8** | 37.6 |
| 28 | 2022-07 | 32.0 | −2.2 | 33.5 |
| 28 | 2024-09 | 34.2 | +2.0 | 40.6 |
| 66 | 2022-03 | 32.4 | +1.8 | 38.7 |
| 66 | 2023-04 | 31.1 | −2.2 | 37.5 |
| 66 | 2023-05 | 33.2 | +2.1 | 40.5 |
| 66 | 2024-04 | 36.8 | +3.5 | 39.0 |
| 66 | 2024-05 | 40.9 | **+4.1** | 42.7 |
| 66 | 2025-04 | 39.4 | −2.3 | 42.8 |
| 66 | 2025-05 | 42.4 | +3.0 | 46.5 |

Route 1's scheduled trip time grew from about 29 to 36 minutes in Aug–Sep 2024, while the actual time rose much less;
route 66 got about 7.6 extra minutes in Apr–May 2024. The factor moved towards 1 because **MBTA added running time to
the timetable**, not because buses got faster. The ratio to the timetable is therefore not a stable target: it changes
whenever the timetable changes. (Separately, MBTA changed how it records this dataset in January 2025; see 5.2.)

### 6.8 Short segments and minute rounding

![Rounding](figures/tvr_08_rounding.png)

| Scheduled segment time (mid-route, 2024) | Share of scheduled time | Median factor | 10th–90th percentile |
|---|---|---|---|
| 1 min | 2.0% | 0.632 | 0.40 – 0.91 |
| 2–3 min | 28.8% | 0.902 | 0.56 – 1.48 |
| 4–7 min | 61.4% | 0.988 | 0.66 – 1.52 |
| 8+ min | 7.7% | 1.103 | 0.78 – 1.79 |

A "1-minute" segment can really be planned at anything from about 30 to 90 seconds, so its factor is unreliable. These
segments are only 2% of scheduled time.

### 6.9 Can the past predict the future better than the timetable?
The decisive test: learn simple lookups on earlier years and score them on a later year they never saw (mean absolute
error per segment, seconds, all segments of the 5 routes).

| Method | Prediction for a segment trip |
|---|---|
| **B0 timetable** | The scheduled time — what gtfs2emis uses |
| **B1 ratio** | Scheduled time ÷ historical median speed factor (segment × day type × hour) |
| **B1 time** | Historical median actual time (segment × day type × hour), ignoring the timetable |
| **Ceiling** | Median actual time per segment × day type × hour of the test year itself — the best such a lookup could do (not a real prediction) |

![Backtest](figures/tvr_09_backtest.png)

| Train | Test | Keys found | B0 | B1 ratio | B1 time | Ceiling |
|---|---|---|---|---|---|---|
| 2022 | 2023 | 99.9% | 77.4 s | 60.0 s (−23%) | **52.0 s (−33%)** | 49.6 s (−36%) |
| 2023 | 2024 | 92.3% | 76.1 s | 71.1 s (−7%) | **66.9 s (−12%)** | 57.1 s (−25%) |
| 2024 | 2025 | 99.8% | 79.5 s | 76.7 s (−4%) | **63.5 s (−20%)** | 53.1 s (−33%) |
| 2022–2024 | 2025 | 99.8% | 79.5 s | 78.7 s (−1%) | **58.8 s (−26%)** | 53.1 s (−33%) |

Per route, train 2023 → test 2024:

| Route | B0 | B1 ratio | B1 time | Ceiling | B1 time vs. B0 |
|---|---|---|---|---|---|
| 1 | 81.0 s | 79.8 s | 76.4 s | 65.8 s | −6% |
| 28 | 77.1 s | 70.2 s | 68.9 s | 58.9 s | −11% |
| 39 | 68.5 s | 61.7 s | 62.5 s | 52.6 s | −9% |
| 66 | 105.2 s | 115.6 s | 100.5 s | 83.0 s | −5% |
| 111 | 63.0 s | 50.6 s | 47.4 s | 41.7 s | −25% |

**Interpretation:**
- **The differences are predictable.** A lookup of past travel times beats the timetable by 12–33% on every unseen year.
- **Predicting travel time beats predicting the ratio**, most clearly after timetable revisions (2024 → 2025: −20% vs
  −4%). For route 66 in 2024, the ratio lookup is even *worse* than the timetable (115.6 s vs 105.2 s) — the timetable
  was revised in Apr–May 2024 (6.7).
- **Lookups have a ceiling** of about 25–36% below the timetable. The remaining error is trip-to-trip variation that
  segment × day type × hour cannot explain; AI 1 needs weather, recent behaviour and calendar features to go further,
  and part of it is pure chance (expressed by AI 1's 10th–90th percentile range).
- In 2024, 7.7% of test segments had no usable history from 2023 (fewer than 20 trips for that segment, day type and
  hour, mostly route changes), which shows why the no-history model version in the plan is needed.

---

## 7. Findings that affect the next phases

| # | Finding | Action |
|---|---|---|
| 1 | Timetable speeds are wrong in two directions: too fast mid-route, far too slow on the padded last segment | Treat the last segment separately (feature `is_last`, or remove padding); report emission effects separately for mid-route and last segments in Phase 3.1 |
| 2 | MBTA revises timetables several times a year (route 1: +7.6 min in Aug–Sep 2024; route 66: +7.6 min in Apr–May 2024) | **Predict actual travel time / speed (km/h)**, not the speed factor; when plugging into gtfs2emis, convert to the factor for the timetable in use |
| 3 | MBTA changed how it records the dataset in January 2025 (`scheduled_headway` fill rate, coverage step) | Check that 2025 targets are comparable before using 2025 as the test year; report with this caveat |
| 4 | Historical travel times already beat the timetable by 12–33%; same-year ceiling 25–36% | Use B1 (travel-time lookup) as the baseline AI 1 must beat; set the SRS target relative to B1, not only B0 |
| 5 | Scheduled times are whole minutes; 1-minute segments are unreliable (2% of time) | Weight segments by length (already planned); consider merging 1-minute segments |
| 6 | Silver Line routes (SL1, SL2, 743, 746_) have 43–78% coverage | Exclude or model separately with a warning |
| 7 | 7.7% of 2024 test segments had no usable 2023 history | Keep the no-history model version (plan, Phase 1.2) |
| 8 | Routes 191–194 and `746_` are not in the 13 Mar 2024 feed; ~30–100 duplicate timepoint rows per month | Check against other feed versions; keep the first duplicate (already done) |

---

## 8. Conclusion and next steps

**GO.** The MBTA data is complete, consistent and linked to GTFS. Real bus speeds differ from timetable speeds
systematically: buses are slower than scheduled mid-route, the last segment is padded, and MBTA's timetable revisions
shift timetable speeds over time. A simple historical lookup already predicts travel times 12–33% better than the
timetable, so AI 1 has a clear, measurable job.

| Next step | Due |
|---|---|
| Write AI 1 success criteria into the SRS: e.g. test MAE ≥ 10% below **B1 time** (and below B0), 10th–90th range covers 75–85% of actual values, errors reported separately for mid-route and last segments | 26 Nov 2026 |
| Agree with the supervisor: target = actual travel time/speed; treatment of the last segment; use of 2025 as test year | Before Phase 2.1 |
| **Phase 1.1:** segment table for all routes with road distances from GTFS shapes (each date matched to the feed valid that day), speeds in km/h, cleaning rules (2–80 km/h, ≥ 100 m), `is_last` flag, Silver Line handling | 29 Nov – 20 Dec 2026 |
| Proof of concept: baseline model on the 5-route sample | 10 Dec 2026 |

---

## Appendix — Reproducing the results

| Notebook | What it does | Runtime |
|---|---|---|
| `notebooks/ai1_phase1_0_checks.ipynb` (run copy: `notebooks/phase-1-0.ipynb`) | Checks 1–4, all routes | ~2 min on Kaggle |
| `notebooks/ai1_timetable_vs_real_speed.ipynb` | Section 6, 5 routes, 10 parts with charts | ~35 s locally; peak memory ~3–4 GB |

- **Inputs:** the 48 monthly CSVs (or the 4 yearly zips) and GTFS feed `20240313`. On Kaggle they are found under
  `/kaggle/input` automatically; locally under `data/raw/`.
- **Outputs:** Parquet tables and figures in `data/interim/phase1_0/` and `data/interim/timetable_vs_real/`
  (`/kaggle/working/...` on Kaggle). The figures in this report are copies in `docs/figures/`.
- **Speeds in km/h** (6.3) use straight-line distances between timepoint stops; road distances from GTFS shapes come
  in Phase 1.1.
