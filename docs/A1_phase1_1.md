# AI Pipeline 1 — Phase 1.1 Report: The Segment Table

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24DSAI)
**Pipeline:** AI 1 — Real-world bus speed model
**Phase:** 1.1 — Segment table with road distances and speeds (planned 29 Nov – 20 Dec 2026)
**Author:** Omar Hazem
**Date:** 1 Dec 2026
**Code:** `src/ai1/` (`mbta.py`, `gtfs.py`, `segments.py`), `src/common/provenance.py`, tests in `tests/`
**Checks notebook:** `notebooks/phase1.1/ai1_phase1_1_checks.ipynb`
**Plain-language guide:** `docs/ai1_phase1.1_explained.md`

---

## 1. Summary

**Status: complete.** The segment table is built for all MBTA bus routes and all 48 months (Jan 2022 – Dec 2025):
**84.1 million segments**, each with scheduled and observed run time, the road distance along the GTFS shape valid
on that day, timetable and observed speed in km/h, and the flags the next phases need. A 5-route sample (routes 1,
28, 39, 66, 111; 12.4 million segments) is ready for the 10 Dec proof of concept.

| Phase 1.1 requirement (Phase 1.0 report, section 8) | Result | Met? |
|---|---|---|
| Segment table for all routes | 157 routes, 48 months, 84.1 M segments kept of 92.1 M built (91.3%) | ✅ |
| Road distances from GTFS shapes, each date matched to the feed valid that day | All 424 archive feeds used; 100% of segments on the exact feed; 99.9% of segments got a distance | ✅ |
| Speeds in km/h | Timetable and observed speed on every segment | ✅ |
| Cleaning rules (2–80 km/h, ≥ 100 m) | Applied and logged per rule, route and month (`cleaning_log.parquet`) | ✅ |
| `is_last` flag | On every segment (16.1% of segments, 23.7% of scheduled time) | ✅ |
| Silver Line handling | `silver_line` flag; coverage reported separately (section 5.1) | ✅ |
| Reproducible, with provenance | One command per table; SHA-256 of every raw input in each Parquet file; 9 unit tests | ✅ |

**Headline numbers (all routes, 2022–2025):**

| | Timetable speed | Observed speed | Factor (observed ÷ timetable) |
|---|---|---|---|
| Mid-route segments | 19.9 km/h | **18.0 km/h** | **0.902** — buses 10% slower than scheduled |
| Last segment | **14.2 km/h** | 20.7 km/h | **1.455** — padding |

The Phase 1.0 findings hold on all routes and with real road distances: buses are slower than the timetable
mid-route on 96% of routes, the last segment is padded on 97% of routes, and the 2025 timetable revisions show up
as a timetable change rather than a change in real speed.

**What the checks found and fixed in this phase:**
1. **A broken day in MBTA's data (9 Dec 2024):** every timepoint of the day is listed twice with conflicting actual
   times. Those trips are now dropped (new cleaning rule, section 5.2).
2. **An integer overflow in the checks notebook** that would have produced negative speeds on the all-routes table
   (sums of a 32-bit column over tens of millions of rows). Fixed; the notebook now also runs month by month where
   needed so the 84 M-row table fits in memory.
3. **The route 66 "5.5× distance" segment** flagged on the preliminary sample is genuine: a Boston Marathon detour
   (section 5.3).

---

## 2. Background

### 2.1 What Phase 1.1 is for
AI 1 learns real bus speeds per road segment, hour and day type, so that gtfs2emis can use them instead of
timetable speeds. Phase 1.0 showed the MBTA arrival/departure data is good enough (GO). Phase 1.1 turns that data —
clock times at timepoints only — into the **training table**: one row per trip per segment with run times,
distances and speeds. No model is trained in this phase.

### 2.2 Key terms (new in this phase)

| Term | Meaning |
|---|---|
| **Segment** | The road between two consecutive timepoints of one trip. |
| **`segment_id`** | `gtfs_route_id \| direction_id \| from_timepoint \| to_timepoint`, e.g. `1\|1\|hynes\|masta`. Stable from 2022 to 2025 (renamed timepoints are mapped to their current name). The key Phase 2 and Phase 3.1 join on. |
| **Road distance** | Distance along the GTFS shape (the route line on the map) between the two timepoint stops. |
| **Feed valid that day** | MBTA publishes a new GTFS version every few days (424 versions in 2022–2025). Each date uses its own version, so detours and redrawn routes are measured as they were. |
| **Factor** | Observed speed ÷ timetable speed = scheduled run time ÷ actual run time (as in Phase 1.0). Reported time-weighted. |
| **Merged timepoint** | A timepoint with no GTFS stop (e.g. Tobin Bridge on route 111) is removed and its two neighbouring segments are joined; `merged_tps` counts how many were absorbed. |

---

## 3. Data

| Dataset | Source | Coverage | Role |
|---|---|---|---|
| MBTA Bus Arrival Departure Times | MBTA Open Data Portal | Jan 2022 – Dec 2025, 48 monthly CSVs, 110.7 M rows | Scheduled and actual times |
| MBTA GTFS archive | `cdn.mbtace.com/archive/<YYYYMMDD>.zip`, index in `data/interim/gtfs_archive_feeds_matched.csv` | 424 versions covering every day of 2022–2025; 6.2 GB of zips (never unpacked) | Stops, shapes, trip stop sequences → road distances |

---

## 4. Method

`python -m src.ai1.segments` processes one month at a time (`build_month`):

| Step | What | Code |
|---|---|---|
| 1 | Read the month; times → seconds into the service day (both time formats; after-midnight times ≥ 86,400 s); drop rows without a trip id and duplicate rows; drop trips that list a stop at the same scheduled time twice | `mbta.read_month` |
| 2 | Map renamed timepoints to their current name (13 renames, e.g. `dudly` → `nubn`) | `mbta.canonical_timepoints`, `timepoint_aliases.csv` |
| 3 | Attach the GTFS feed valid on each service date | `gtfs.feed_for_dates` |
| 4 | Drop timepoints whose stop is not in that feed (virtual timepoints on bridges and in tunnels, stop ids that changed); neighbours are merged | `segments.drop_stops_not_in_gtfs` |
| 5 | Pair consecutive timepoints into segments; scheduled and actual run time | `segments.make_segments` |
| 6 | Road distance per trip pattern (route, direction, ordered timepoint stops) and feed, cached per feed | `gtfs.distances_for_feed` |
| 7 | Speeds, factor, day type, hour and flags | `segments.add_derived` |
| 8 | Cleaning rules, each logged | `segments.clean` |
| 9 | Write `data/interim/ai1_phase1_1/<name>/month=YYYY-MM/segments.parquet` with raw-file hashes | `provenance.write_parquet` |

**How the distance is found (step 6).** The timepoint stops are projected **in order** onto a GTFS shape (dynamic
programming over candidate positions within 60 m of the line), which measures loop routes correctly. The shape is
chosen in this order; `dist_method` records which one worked:

| `dist_method` | Shape used | Share of segments |
|---|---|---|
| `stop_sequence` | A shape of the same route and direction whose GTFS trips serve these stops in this order | **98.1%** |
| `pairwise` | No shape fits the whole trip; each segment measured on its own | 0.8% |
| `geometric` | A shape of the same route and direction that passes all stops in order | 0.7% |
| `stop_sequence_other_route` | A shape of another route serving these stops in order (MBTA files some combined services under one id, e.g. 62/76 via Hanscom = GTFS 627) | 0.4% |

**Cleaning rules** (in this order; Phase 1.0 recommended 2–80 km/h and ≥ 100 m, as used by gtfs2emis):
missing actual time · non-positive scheduled or actual time · no distance · shorter than 100 m · observed speed
outside 2–80 km/h. Unlike Phase 1.0's loose factor filter (0.2–5), cleaning is on **speed**, so genuinely fast runs
on padded last segments (e.g. 378 m in 55 s) are kept.

---

## 5. Results

### 5.1 Cleaning funnel

| Step | All routes | Share | 5-route sample | Share |
|---|---|---|---|---|
| Timepoint rows in the raw files | 110,683,894 | | 16,185,788 | |
| Rows without a trip id | 10,827 | 0.01% | 2,583 | 0.02% |
| Duplicate rows | 847 | 0.00% | 34 | 0.00% |
| Rows of trips with a timepoint listed twice (5.2) | 150,649 | 0.14% | 15,298 | 0.09% |
| Timepoints not in the day's GTFS feed (merged) | 2,782,102 | 2.5% | 1,021,279 | 6.3% |
| **Segments built** | **92,124,465** | 100% | **13,482,768** | 100% |
| Removed: missing actual time | 7,621,864 | 8.3% | 1,056,463 | 7.8% |
| Removed: non-positive time | 71,092 | 0.08% | 3,895 | 0.03% |
| Removed: no distance | 72,357 | 0.08% | 188 | 0.00% |
| Removed: shorter than 100 m | 72,827 | 0.08% | 0 | 0% |
| Removed: speed outside 2–80 km/h | 219,718 | 0.24% | 25,312 | 0.19% |
| **Segments kept** | **84,066,607** | **91.3%** | **12,396,910** | **91.9%** |

![Share of segments kept, by month](figures/phase1_1_kept_by_month.png)

- **Missing actual times are the only large loss** (8.3%), the same MBTA coverage gap Phase 1.0 measured (93.0% of
  rows have an actual time). Every other rule removes well under 1%.
- The share kept is stable at 88–92% per month through 2024 and steps up to about 93% in 2025, matching the
  January 2025 change in how MBTA records the dataset (Phase 1.0, 5.2). Lowest month: June 2023 (87.8%), also
  Phase 1.0's lowest-coverage month.
- Route 111's Tobin Bridge timepoints explain why the sample merges 6.3% of its timepoints (route 111 alone: 467 k
  segments with a merged timepoint).
- 45,100 of the 72,827 segments under 100 m are on route 120.

**Routes with the lowest share kept** (all routes; median route 93.3%; 9 of 157 routes below 80%):

| Route | Segments built | Kept | Main reason |
|---|---|---|---|
| 7001 | 462 | 0% | Not in any GTFS feed (special service) |
| 600 | 4,788 | 1.6% | Almost no actual times (special service) |
| 746_ (SL Waterfront) | 399,946 | 32.9% | Missing actual times |
| SL2 | 1,054,700 | 60.8% | Missing actual times |
| 171 | 14,590 | 64.6% | Missing actual times (low-frequency) |
| 8007 | 23,746 | 64.7% | Missing actual times (special service) |
| SL1 | 1,903,901 | 64.7% | Missing actual times |
| 553 | 133,902 | 69.2% | Missing actual times |
| 743 (SL3) | 1,893,569 | 70.4% | Missing actual times |

The Silver Line remains the weak spot (SL1, SL2, SL3/743, 746_: 33–82% kept), while SL4 and SL5, which run on
streets, keep 91–92%. Silver Line segments are 7.0% of the table and flagged `silver_line`.

### 5.2 A data defect: 9 December 2024

The first all-routes check showed a dip in December 2024 (85.7% kept). It comes from a single day: on
**9 Dec 2024 MBTA's file lists every timepoint twice** under different `time_point_order` values, and the two copies
have conflicting actual times (e.g. route 1 leaving Nubian at 12:03 in one copy and 13:31 in the other). The
original de-duplication works on `time_point_order`, so it did not catch this, and the 29,088 mid-route segments
kept from that day had a factor of 0.72 against about 0.88 on every other day.

**Fix:** a trip that lists the same stop at the same scheduled time twice is dropped in `mbta.read_month` (logged as
`timepoint_rows_ambiguous_trip`; unit test added). Across all 48 months this affects 11,620 trips: 10,562 on
9 Dec 2024 and 1,058 spread over 276 other days (about 4 a day). After the rebuild, 5,771 mid-route segments
remain on 9 Dec 2024 with a normal factor of 0.915, and the December dip is gone.

### 5.3 Distances

**Coverage.** 99.9% of segments with an actual time got a distance. Of the 72,357 without one, 72,243 lie on no
shape of the day's feed — mostly routes 74–78 and 96 in 2022 (around Harvard) — and 285 belong to route 7001,
which is in no feed.

**Road vs. straight-line distance** (976,850 distinct segment geometries; a geometry = segment × feed × distance):

| Road ÷ straight line | Geometries | Share of segment rows | Observed speed with road distance | … if straight-line distance were used |
|---|---|---|---|---|
| < 0.98 (impossible) | 127 | 0.02% | 13.7 km/h | 14.9 km/h |
| 0.98 – 1.5 | 828,609 | 87.5% | 18.2 km/h | 16.2 km/h |
| 1.5 – 2.5 | 141,951 | 10.1% | 19.4 km/h | 10.6 km/h |
| 2.5 – 5 | 35,445 | 2.2% | 20.9 km/h | 6.9 km/h |
| > 5 | 3,622 | 0.2% | 24.1 km/h | 3.8 km/h |

Median ratio 1.14. This table is the strongest check that the distances are right: **where the road is much longer
than the straight line, observed speeds with road distances stay in the normal 18–24 km/h range**, while straight-line
distances would imply buses crawling at 4–7 km/h. The long ratios are terminal loops and detours (e.g. routes 7, 9
and 10 at City Point, the SL1 terminal loop `trmb1 → trmb2`, routes 71/73 at Watertown), not measurement errors.

- **Ratio < 0.98:** one Watertown segment on routes 71 and 73 (`mtsty → bally`), at most 23 m shorter than the
  straight line (stops slightly off the drawn route); 12,643 rows (0.015%). Harmless.
- **Route 66 `brkvl → school` (5.5×), flagged on the preliminary sample:** these 273 trips run only on
  **17 Apr 2023, 15 Apr 2024 and 21 Apr 2025 — Boston Marathon Mondays** — when route 66 detours. In 2025 the
  `school` timepoint is stop 1313 (Harvard St @ Washington St), 220 m from the previous stop in a straight line, but
  the detour shape is 1,219 m; with that distance the observed speed is a plausible 12.6 km/h (2.3 km/h with the
  straight line). The distance is real; kept.

**Stability over time.** Of 2,688 segment ids, 249 (10.2% of rows) have a distance spread (p95 − p05) / median
above 10%, i.e. MBTA redrew the shape at some point (detours, construction, moved stops; e.g. `32|0|green|clsq`,
`15|0|upham|kane`). This is intended: each date is measured on the shape valid that day. 694 segment ids have
a single distance throughout.

### 5.4 Speeds: timetable vs. observed

![Mid-route speeds and weekday factor by hour, all routes](figures/phase1_1_speeds.png)

**By year, all routes** (time-weighted; road distances):

| Year | Mid-route timetable | Mid-route observed | Mid-route factor | Last segment timetable | Last segment observed | Last segment factor |
|---|---|---|---|---|---|---|
| 2022 | 20.6 km/h | 18.8 km/h | 0.912 | 14.8 km/h | 21.2 km/h | 1.433 |
| 2023 | 20.4 | 18.2 | 0.892 | 14.2 | 20.9 | 1.471 |
| 2024 | 19.9 | 17.6 | 0.889 | 14.2 | 20.5 | 1.438 |
| 2025 | 19.1 | 17.4 | 0.914 | 13.7 | 20.2 | 1.479 |

**5-route sample, compared with Phase 1.0:**

| | Phase 1.0 (straight-line, factor filter 0.2–5) | Phase 1.1 (road distance, 2–80 km/h) |
|---|---|---|
| Mid-route factor, 2022–2025 | 0.921 | **0.917** |
| Last-segment factor, 2022–2025 | 1.523 | **1.713** |
| Mid-route factor by year | — | 0.915, 0.897, 0.905, 0.948 |

![Mid-route speeds and weekday factor by hour, 5-route sample](figures/phase1_1_sample5_speeds.png)

In words:
- **Mid-route, buses are about 10% slower than the timetable**, every year, on all routes (median route 0.898;
  10th–90th percentile of routes 0.78–0.98; 96% of routes below 1). The sample agrees with Phase 1.0 (0.917 vs 0.921),
  which confirms the table: the factor does not depend on distance, so it should not change, and it does not.
- **The last segment is padded**: buses drive 45% faster than the timetable on all routes, 71% on the 5 sample
  routes; 97% of routes have a last-segment factor above 1. The sample value is higher than Phase 1.0's (1.71 vs
  1.52) because Phase 1.0 removed factors above 5, which cut off the most padded runs (route 1's last segment:
  factor 4.45 now vs 2.16 in Phase 1.0).
- **Road speeds are higher than Phase 1.0's straight-line speeds** (sample, March 2024: Phase 1.0 13.5 km/h timetable
  / 11.7 observed mid-route); road distances are longer, so speeds rise, but timetable and observed rise together.
- **2025:** the timetable speed drops (19.9 → 19.1 km/h all routes; 16.0 → 14.9 km/h on the sample) more than the
  observed speed (17.6 → 17.4; 14.5 → 14.1). MBTA added running time; the factor moved towards 1 because the
  timetable changed. This supports predicting real travel time/speed rather than the factor (Phase 1.0, finding 2).
- **Silver Line:** mid-route factor 0.970, last segment 1.383 — closer to the timetable than other routes.

**Time of day and day type** (weekday mid-route factor, all routes):

| Year | Early 5–6 | AM peak 7–9 | Midday 10–14 | PM peak 15–18 | Evening/night |
|---|---|---|---|---|---|
| 2022 | 0.931 | 0.898 | 0.915 | 0.897 | 0.905 |
| 2023 | 0.920 | 0.887 | 0.891 | **0.871** | 0.887 |
| 2024 | 0.908 | 0.886 | 0.901 | 0.879 | 0.880 |
| 2025 | 0.911 | 0.924 | 0.909 | 0.916 | 0.911 |

Mid-route by day type: weekday 0.899, Saturday 0.915, Sunday 0.916. Peaks are slowest relative to the timetable
up to 2024; in 2025 the revised timetables flatten the pattern. The hourly chart is noisy at 1–3 a.m. (few routes,
a mix of after-midnight and very early trips); worth a look in Phase 1.2.

### 5.5 Flags for the next phases

| Flag | Share of segments | Use |
|---|---|---|
| `is_last` (last segment) | 16.1% (23.7% of scheduled time) | Treat separately or as a feature (padding) |
| `sched_1min` (scheduled run time ≤ 60 s) | 5.6% (1.2% of scheduled time) | Down-weight or merge (minute rounding, Phase 1.0, 6.8) |
| `tt_kmh_out_of_range` (timetable speed outside 2–80 km/h) | 0.1% | gtfs2emis clamps these; Phase 3.1 must do the same |
| `merged_tps > 0` | 1.4% | Segment spans a removed virtual timepoint (111, SL1, 743, 501/504/505, SL3, 62) |
| `silver_line` | 7.0% | Model separately or with a warning (coverage) |
| `feed_exact = False` | 0% | All dates measured on their own feed |
| `n_stops_between` missing | 0.7% | Distance found without a stop sequence (`geometric`) |

### 5.6 Hand-off: segment ids

| | All routes | 5-route sample |
|---|---|---|
| Segment ids | 2,688 | 173 |
| … with ≥ 1,000 trips | 2,017 (99.8% of rows) | 88 (99.9% of rows) |
| … present in all four years | 2,055 | 102 |
| GTFS routes | 150 | 5 |

The table has 33 columns (listed in `segments.COLUMNS` and explained in `docs/ai1_phase1.1_explained.md`, section 8).
It is 1.6 GB of Parquet for all routes and 160 MB for the sample.

---

## 6. Findings that affect the next phases

| # | Finding | Action |
|---|---|---|
| 1 | Mid-route factor 0.90 and last-segment factor 1.46 on all routes; same pattern on 96–97% of routes | Keep `is_last` as a feature / separate treatment; report Phase 3.1 emission effects separately for mid-route and last segments |
| 2 | The 2025 timetable revisions lower timetable speed more than observed speed | Confirms Phase 1.0: target = actual travel time / speed, not the factor |
| 3 | MBTA's data has occasional broken days (9 Dec 2024: every timepoint twice) | New cleaning rule in place; Phase 1.2 should add a per-day sanity check (daily factor, rows per trip) to catch other defects |
| 4 | Segment distances change when MBTA redraws shapes (249 segment ids vary by > 10%) | Use `dist_m` of each row (not a per-segment constant) in the model and in Phase 3.1 |
| 5 | 2025 is cleaner (93% kept vs 90–91%) and its timetables differ | Check comparability before using 2025 as the test year (Phase 1.0 finding 3 still open) |
| 6 | Silver Line SL1/SL2/SL3/746_ keep only 33–82% of segments | Exclude or model separately with a warning (`silver_line` flag) |
| 7 | Night hours 1–3 a.m. are noisy | Inspect in Phase 1.2; consider pooling night hours |
| 8 | 1-minute segments are 5.6% of segments but 1.2% of time | Weight by scheduled time or distance in Phase 2 |

---

## 7. Conclusion and next steps

**Phase 1.1 is complete.** The segment table covers all routes and all four years, uses the exact GTFS version for
every date, and its distances pass an independent check (observed speeds stay plausible exactly where road and
straight-line distances differ most). The speed patterns agree with Phase 1.0 on the sample and generalise to all
routes. Two problems found on the way — a broken day in MBTA's data and an overflow in the checks notebook — are
fixed.

| Next step | Due |
|---|---|
| **Proof of concept:** baselines on the 5-route sample — B0 timetable, B1 historical travel-time lookup (segment × day type × hour) — scored on held-out months | 10 Dec 2026 |
| Phase 1.2: features — calendar (holidays, school terms), weather (NOAA, Boston Logan), road type (OpenStreetMap), recent behaviour on the segment; per-day sanity check | Dec 2026 |
| Agree with the supervisor: target = travel time/speed; last-segment treatment; 2025 as test year; Silver Line | Before Phase 2.1 |
| Phase 2: B0/B1 baselines on all routes, then LightGBM with a 10th–90th percentile range (train Jan 2022 – Jun 2024, validate Jul–Dec 2024, test 2025) | Dec 2026 – Feb 2027 |

---

## Appendix — Reproducing the results

From the project folder, with the virtual environment active:

```bash
python -m src.ai1.gtfs download              # 424 GTFS versions, 6.2 GB; resumable
python -m src.ai1.segments --sample --force  # 5-route sample: ~1 min, peak ~1.6 GB RAM
python -m src.ai1.segments --force           # all routes: ~4 min, peak ~3.6 GB RAM (distance cache already built)
python -m pytest tests/                      # 9 unit tests
```

Then open `notebooks/phase1.1/ai1_phase1_1_checks.ipynb` and set `NAME` to `segments` or `segments_sample5`
(about 20 s and 4 GB RAM for all routes).

- **Outputs:** `data/interim/ai1_phase1_1/segments/` and `.../segments_sample5/` (one `month=YYYY-MM/segments.parquet`
  per month, plus `cleaning_log.parquet` and `no_distance_reasons.parquet`); distance cache in
  `.../pattern_distances_v3/`; figures in `.../figures/` (copies in `docs/figures/phase1_1_*.png`).
- **Provenance:** each Parquet file stores the SHA-256 of the monthly CSV and of every GTFS feed it used
  (`src.common.provenance.read_provenance(path)`).
- The road-vs-straight-line table (5.3) and the 9 Dec 2024 analysis (5.2) were computed with one-off scripts on the
  same tables; the checks notebook covers sections 5.1, 5.3 (ratio, stability), 5.4, 5.5 and 5.6.
