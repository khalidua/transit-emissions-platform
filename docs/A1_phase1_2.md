# AI Pipeline 1 — Phase 1.2 Report: Features

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24DSAI)
**Pipeline:** AI 1 — Real-world bus speed model
**Phase:** 1.2 — Add features (planned 29 Nov – 20 Dec 2026)
**Author:** Omar Hazem
**Date:** 4 Dec 2026
**Code:** `src/ai1/calendar_features.py`, `weather.py`, `osm_features.py`, `features.py` (builds the table),
`feature_check.py` (ablation); tests in `tests/test_ai1_features.py`
**Inputs:** Phase 1.1 segment table (`docs/A1_phase1_1.md`); proof of concept (`docs/A1_poc.md`)

---

## 1. Summary

**Status: features built and tested.** Every segment trip now carries five groups of features: calendar, weather,
segment, road (OpenStreetMap) and recent behaviour. On the 5-route sample, with the proof-of-concept setup
(train Jan 2022 – Jun 2024, test 2025), the model improves from 62.5 s to **56.5 s mean absolute error per segment
trip — 34% better than the timetable and 12% better than the historical travel-time lookup (B1 time)**, which
meets the draft success criterion (≥ 10% below B1).

| Test 2025, 5-route sample | MAE per segment trip | vs. timetable | vs. B1 time |
|---|---|---|---|
| B0 timetable (gtfs2emis today) | 85.7 s | — | +33.9% |
| B1 time (historical median travel time) | 64.0 s | −25.3% | — |
| LightGBM, PoC features | 62.5 s | −27.0% | −2.3% |
| **LightGBM, all Phase 1.2 features** | **56.5 s** | **−34.1%** | **−11.7%** |

**Findings**
1. **Recent behaviour is what matters.** The same segment's travel times over the previous 28 days (strictly
   before the trip's date) carry almost all of the gain (62.5 → 56.9 s) and 85% of the model's gain-importance.
   It captures roadworks, detours and slow periods that a fixed history cannot (e.g. autumn 2024).
2. **Calendar and segment features help a little** (−0.5 s each); **weather does not** — on these routes buses
   are not systematically slower in rain or snow (section 5.3).
3. **Road features (OpenStreetMap) add nothing where history exists**, and help only slightly on routes the model
   has never seen (−1.2% when trained on four routes). Their real test is training on all routes (Phase 2).
4. **Routes with no history remain the weak spot:** ~12% better than the timetable vs 34% for known routes. This
   is the case for new routes, fleet scenarios and Cairo.

---

## 2. Features

| Group | Features | Source | Code |
|---|---|---|---|
| Time | month, weekday, day type, hour, holiday, next to a holiday, school day, school vacation, Marathon day, days to Christmas | `holidays` package (US + Massachusetts), `src/ai1/school_calendar.csv` | `calendar_features.py` |
| Weather | temperature, precipitation (hour, 3 h, day so far), rain, snow (now / last 24 h), heavy precipitation, fog, thunder, visibility, wind, freezing — at the trip's scheduled clock hour | Logan airport METAR reports (IEM archive) | `weather.py` |
| Segment | length, stops in between, timetable speed, stop density, position in trip, route type (frequent / local / commuter / other) | Phase 1.1 table, GTFS `route_desc` | `features.py` |
| Road | share of length on major / secondary / tertiary / minor roads and busways, bus-lane share, one-way share, lanes, speed limit, traffic signals / crossings / stop signs per km | OpenStreetMap (Geofabrik Massachusetts extract, Dec 2026) | `osm_features.py` |
| Recent behaviour | mean actual time of the same segment × day type × hour over the last 28 days (and its trip count, and ratio to scheduled time); segment actual ÷ scheduled time over 28 and 7 days; route actual ÷ scheduled over 28 days and yesterday | Phase 1.1 table, **days strictly before the row's date** | `features.py` |

### 2.1 No leakage
Recent-behaviour windows are closed on the left: a row on day *d* sees days [*d* − 28, *d*), never *d* itself.
Checked by hand (route 1, MIT → Hynes, weekdays 8 am, 12 Mar 2025: feature 334.27 s from 116 trips = the mean of
the 28 days before, not the same-day mean of 332 s) and by unit tests. Weather uses the hour of the trip, which in
forecast mode will come from the weather forecast (plan, Phase 3.3).

### 2.2 Data sources and checks
- **Weather:** NOAA's Global Hourly (ISD) files for Logan **stop at the end of August 2025**, inside the test year.
  The same airport reports archived by the Iowa Environmental Mesonet are complete through Dec 2025 and agree with
  NOAA on Jan 2022 – Aug 2025: hourly temperature correlation 0.99998 (mean difference 0.03 °C), daily
  precipitation correlation 0.994, rain / snow hours identical in 99.8% / 99.7% of hours. IEM is used for all years.
- **School calendar:** exact Boston Public Schools calendars for 2021–2025 are not reliably published online
  (aggregator sites contradict each other). School years follow the BPS pattern (first day = Thursday after Labor
  Day — confirmed for 2025-26 — last day ~20 June, winter break ~24 Dec – 1 Jan), giving 181–183 school days per
  year (legal minimum 180); February and April vacations are the weeks of Presidents' Day and Patriots' Day. The
  dates are in `school_calendar.csv` and can be corrected there.
- **Road matching:** each segment's most-used GTFS shape is sampled every 10 m and matched to the nearest OSM road
  within 20 m; 99.99% of points matched on the sample. Rare detours that follow other routes' roads (e.g. route 66
  along route 57) use the shortest shape of any route that passes both stops. Limitation: today's map is used for
  2022–2025 (bus lanes and signals added during that period are attributed to the whole period).

---

## 3. Results on the 5-route sample (test 2025)

Same setup as the proof of concept: LightGBM median model, early-stopped on Jul – Dec 2024, scored once on 2025
(3.10 M segment trips). Each row adds one group to the PoC features; the last adds all.

| Model | MAE | Mid-route | Last segment | Bias |
|---|---|---|---|---|
| B0 timetable | 85.7 s | 73.8 s | 175.1 s | +5.1 s |
| B1 time | 64.0 s | 62.9 s | 71.9 s | −25.6 s |
| PoC features | 62.5 s | 63.6 s | 54.8 s | −24.1 s |
| + weather | 62.6 s | 63.6 s | 55.6 s | −24.5 s |
| + road | 62.4 s | 63.4 s | 55.2 s | −23.7 s |
| + calendar | 62.0 s | 63.0 s | 54.4 s | −24.1 s |
| + segment | 61.9 s | 62.9 s | 54.4 s | −23.2 s |
| + recent behaviour | 56.9 s | 57.8 s | 50.2 s | −16.6 s |
| **+ all groups** | **56.5 s** | **57.3 s** | **49.9 s** | **−16.3 s** |

**By route (MAE, s):**

| Route | B0 | B1 time | PoC features | All groups | vs. B1 time |
|---|---|---|---|---|---|
| 1 | 76.0 | 58.1 | 59.2 | **52.8** | −9.1% |
| 28 | 88.5 | 58.3 | 59.5 | **53.9** | −7.5% |
| 39 | 63.4 | 50.9 | 52.0 | **47.0** | −7.7% |
| 66 | 127.3 | 112.3 | 99.9 | **87.8** | −21.8% |
| 111 | 76.7 | 48.3 | 48.7 | **46.0** | −4.8% |

The model with all groups beats B1 time on every route; mid-route by 9%, on the last segment by 31%. Recent
behaviour also reduces the model's bias (−24 → −16 s): it follows slow periods instead of predicting the
long-run median.

**Feature importance (all groups, gain):** recent mean time of the segment × day type × hour 85%, segment id 9%,
scheduled time 2%, its ratio to the recent time 1%, hour 1%; every calendar, weather and road feature below 0.5%.

---

## 4. Routes the model has never seen

Each route held out in turn; the model is trained on the other four (no segment id, no direction).

| Held-out routes, 2025 | MAE | vs. timetable |
|---|---|---|
| B0 timetable | 85.7 s | — |
| New route, PoC features | 76.5 s | −10.7% |
| New route + calendar, weather, segment | 76.4 s | −10.8% |
| New route + calendar, weather, segment, road | **75.5 s** | **−11.9%** |
| Route not in training but with its last 28 days known (+ recent behaviour) | 58.2 s | −32.1% |

| Held-out route | Without road | With road |
|---|---|---|
| 1 | 74.7 s | 76.8 s |
| 28 | 70.7 s | **64.5 s** |
| 39 | 59.9 s | 61.6 s |
| 66 | 109.7 s | 113.7 s |
| 111 | 70.6 s | **66.7 s** |

Road features help on two routes and hurt on three: with four training routes the model cannot learn general rules
about roads (all five sample routes are also "frequent" routes, so route type cannot help either). A route that is
missing from training but running — the normal case in Boston — is predicted almost as well as a known one once its
recent behaviour is available (58.2 s vs 56.5 s).

---

## 5. What the features show about the data

### 5.1 Calendar
On weekdays, buses run slower relative to the timetable on school days (scheduled ÷ actual time 0.98) than on
non-school weekdays (1.02). Holidays are the most useful calendar feature in the model.

### 5.2 Recent behaviour
History goes stale: in Sep – Nov 2024 buses on the sample routes ran much slower than in any earlier period, and the
2022 – mid-2024 history predicted 40–50 s too fast per segment (`docs/A1_poc.md`, section 5). A 28-day window
follows such shifts.

### 5.3 Weather

| Weather at the trip's hour (test 2025) | Segment trips | B1 time | All groups |
|---|---|---|---|
| Dry | 2.49 M | 64.3 s | 56.7 s |
| Light rain | 0.27 M | 64.4 s | 56.7 s |
| Heavy rain (≥ 2.5 mm/h) | 0.04 M | 67.9 s | 59.3 s |
| Snow (now or last 24 h) | 0.30 M | 60.8 s | 54.1 s |

Weekday mid-route trips, actual time ÷ the segment's recent (28-day) mean: dry 0.969, light rain 0.968, heavy rain
0.966, snowing 0.962 (all 2022–2025). **Bad weather does not slow these buses systematically**; it makes trips
less predictable (errors are 3–4 s higher in heavy rain for every method). The model gains nothing from weather on
these routes; it is kept for the all-routes model and for other cities.

---

## 6. All routes

The feature table for all routes is built: `data/features/ai1/segments/month=YYYY-MM/features.parquet`,
48 months, **84,066,607 rows** (= the Phase 1.1 table), 66 columns, 2.0 GB.

| Check | Result |
|---|---|
| Recent behaviour present | 99.6% of rows (segment × day type × hour, 28 days); missing = no earlier history (start of 2022, new segments) |
| Route "yesterday" present | 97.6% (weekday-only routes have no Sunday, so Monday has no "yesterday") |
| Weather, calendar | 100% of rows |
| Road features | 2,686 of 2,688 segment ids; 99.85% of the sampled points matched to a road; speed limit tagged for 87% |
| Route type (GTFS) | 104 local, 24 frequent (Key Bus, incl. Silver Line), 15 commuter, 7 other routes |
| Leakage spot check | 3 random rows on routes 57 and SL2 (2024), recomputed by hand from the 28 days before: identical |

Road features across all segment ids: median 50% of the length on major roads, 5.1 traffic signals per km
(75th percentile 8.5), typical speed limit 40 km/h (25 mph). Runtime: road features 7.7 min (peak 2.8 GB RAM),
recent behaviour + table 6.5 min (peak 1.4 GB).

The ablation (sections 3–4) was run on the sample only; on all routes it belongs to Phase 2 (baselines, tuning,
no-history version trained on ~150 routes).

---

## 7. Findings that affect the next phases

| # | Finding | Action |
|---|---|---|
| 1 | Recent behaviour (previous 28 days) drives the gain; the model needs recent MBTA data | Phase 2 trains with it; the platform needs the last 4 weeks of arrival data for Boston (forecast mode, Phase 3.3) |
| 2 | Success criterion (≥ 10% below B1 time) met on the sample: −11.7% | Confirm on all routes in Phase 2; agree B1 = travel-time lookup with the supervisor |
| 3 | Weather adds nothing on these routes | Keep the group; report its effect in the Phase 2 ablation and the bad-weather error table |
| 4 | New routes (no history): ~12% better than the timetable only | Train the no-history version on all routes with road features; report it separately (Cairo, scenarios) |
| 5 | School calendar dates are rule-based for 2021–2025 | Replace with official BPS dates if available (`school_calendar.csv`) |
| 6 | OSM map is today's | Acceptable for 2022–2025; note in the thesis |

---

## Appendix — Reproducing

```bash
pip install holidays osmium scipy
python -m src.ai1.weather                 # weather download (IEM, 5 small CSVs)
# OSM: data/raw/osm/massachusetts-YYYYMMDD.osm.pbf from download.geofabrik.de (312 MB)
python -m src.ai1.osm_features --sample   # road features per segment id (~2 min)
python -m src.ai1.features --sample       # feature table (~40 s) -> data/features/ai1/segments_sample5/
python -m src.ai1.feature_check           # ablation (~11 min, peak ~4.2 GB RAM)
python -m pytest tests/                   # 16 unit tests
```

Drop `--sample` for all routes. On a laptop with little free RAM, run each under
`systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 -E POLARS_MAX_THREADS=4 nice -n 10 …`.
