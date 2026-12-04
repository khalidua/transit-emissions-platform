# AI 1 — Phase 1.1 Explained: Building the Segment Table

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24DSAI)
**Pipeline:** AI 1 — real-world bus speed model
**Phase:** 1.1 — build the segment table (planned 29 Nov – 20 Dec 2026; 5-route sample for the proof of concept by 10 Dec)
**Purpose of this document:** explain, in plain language, what Phase 1.1 does, why, how the code works, and how to
read its output. It is a guide, not the phase report (the report with final numbers comes after the full run).

---

## Contents

1. [The big picture: why AI 1 exists](#1-the-big-picture-why-ai-1-exists)
2. [What Phase 1.1 produces](#2-what-phase-11-produces)
3. [The raw data we start from](#3-the-raw-data-we-start-from)
4. [One real trip, step by step](#4-one-real-trip-step-by-step)
5. [The pipeline: the steps the code performs](#5-the-pipeline-the-steps-the-code-performs)
6. [Problems found while building it, and the fixes](#6-problems-found-while-building-it-and-the-fixes)
7. [Cleaning rules](#7-cleaning-rules)
8. [The output table, column by column](#8-the-output-table-column-by-column)
9. [Results so far (5-route sample)](#9-results-so-far-5-route-sample)
10. [Where the code lives, and why it is in `.py` files](#10-where-the-code-lives-and-why-it-is-in-py-files)
11. [How to run it](#11-how-to-run-it)
12. [Explore it yourself in a notebook](#12-explore-it-yourself-in-a-notebook)
13. [Status and what comes next](#13-status-and-what-comes-next)
14. [Glossary](#14-glossary)

---

## 1. The big picture: why AI 1 exists

The platform estimates bus pollution with the R package **gtfs2emis**. Roughly:

> **pollution = distance driven × emission factor**, and the emission factor depends on **speed**

Slow driving (stop-and-go traffic) produces much more pollution per kilometre than smooth driving.

gtfs2emis takes the speed from the **timetable** (GTFS): *distance ÷ scheduled time*. But real buses do not drive at
timetable speed. Phase 1.0 showed that in the middle of a trip buses are about 8–10% slower than scheduled, and on
the last stretch of a trip they are much *faster* than scheduled (the timetable adds spare minutes there). So the
speeds gtfs2emis uses are wrong, and so are the emissions for each road segment and hour.

**AI 1's job:** predict the *real* speed of a bus on each piece of road, at each hour and day type, so gtfs2emis can
use realistic speeds instead of timetable speeds.

To train a model you need many examples of the form:

> "On **this piece of road**, at **this hour**, the timetable said **X km/h**, the bus actually drove **Y km/h**."

**Phase 1.1 builds that collection of examples.** It is the training data. There is no machine learning in this
phase yet.

---

## 2. What Phase 1.1 produces

One big table — the **segment table** — with **one row per bus trip per segment**. A *segment* is the stretch of
road between two consecutive timepoints of a trip (timepoints are explained in section 3).

For each row we know: which route, direction, day and hour; the road distance; how long the timetable said it
should take; how long it actually took; and therefore the timetable speed and the real speed.

Size: about **12.4 million rows** for the 5 sample routes over 2022–2025, and roughly 60–70 million for all routes.
It is saved as one Parquet file per month in `data/interim/ai1_phase1_1/`.

---

## 3. The raw data we start from

### 3.1 MBTA Bus Arrival Departure Times

MBTA does not record a bus's time at every stop. It records times only at a few key stops on each trip, called
**timepoints** (about 7–11 per trip). For each timepoint of each trip, the file has one row:

| Column | Meaning | Example |
|---|---|---|
| `service_date` | The day of service | 2024-03-13 |
| `route_id` | Route, as MBTA writes it | `01` (= route 1) |
| `direction_id` | `Inbound` or `Outbound` | Inbound |
| `half_trip_id` | Identifies one trip in one direction | 62455179 |
| `stop_id` | The stop where the timepoint is | 64000 |
| `time_point_id` | Short name of the timepoint | `nubn` (Nubian) |
| `time_point_order` | Position of the timepoint in the trip (1, 2, 3, …) | 8 |
| `point_type` | `Startpoint`, `Midpoint` or `Endpoint` | Endpoint |
| `scheduled` | When the bus *should* leave the timepoint | 08:05 |
| `actual` | When the bus *actually* left | 08:01:27 |

48 monthly files (Jan 2022 – Dec 2025), about 110 million rows. **There are no distances and no speeds in this
data, only times.**

Two details learned in Phase 1.0 that the code handles:
- Times are stored on the fake date `1900-01-01` (and `1900-01-02` after midnight). They are local Boston time,
  despite the `Z` at the end.
- The time format differs between 2022 (`1900-01-01 06:05:00.000`) and later years (`1900-01-01T06:05:00Z`).

### 3.2 MBTA GTFS feeds (the "map")

GTFS is the standard format for public-transport timetables. The files we use from it:

| File | What it gives us |
|---|---|
| `stops.txt` | Location (latitude, longitude) of every stop |
| `shapes.txt` | The exact path each bus route drives, as a line of points on the map |
| `trips.txt` | Which route, direction and shape each GTFS trip uses |
| `stop_times.txt` | The list of stops each GTFS trip serves, in order |
| `routes.txt` | Route ids and names (e.g. route id `741` = short name `SL1`) |

MBTA publishes a **new version of its GTFS several times a month** (detours, construction, new schedules). The
archive has **424 versions** covering 2022–2025. Each version is valid for a range of dates, listed in
`data/interim/gtfs_archive_feeds_matched.csv`. This is why the code downloads so many files.

---

## 4. One real trip, step by step

Route 1 inbound (Harvard → Nubian), Wednesday 13 March 2024, leaving Harvard at 07:37. This is what it looks like in
the finished table:

| From | To | Leaves (scheduled) | Road distance | Timetable speed | Real speed | Last segment? |
|---|---|---|---|---|---|---|
| hhgat (Harvard) | maput | 07:37 | 760 m | 22.8 km/h | 18.5 km/h | no |
| maput | cntsq (Central Sq) | 07:39 | 1038 m | 20.8 | 18.7 | no |
| cntsq | mit | 07:42 | 1057 m | 15.9 | 13.4 | no |
| mit | hynes | 07:46 | 1382 m | **27.6** | **15.7** | no |
| hynes | masta | 07:49 | 715 m | 8.6 | 10.8 | no |
| masta | Wasma | 07:54 | 787 m | 11.8 | 12.3 | no |
| Wasma | Melwa | 07:58 | 1306 m | 11.2 | 15.8 | no |
| Melwa | nubn (Nubian) | 08:05 | 378 m | **3.2** | **24.8** | **yes** |

How each row was made:

1. **Pair consecutive timepoints.** The trip has 9 timepoints, so it has 8 segments: Harvard → maput, maput →
   Central Sq, …
2. **Compute the two times.**
   - scheduled run time = scheduled time at the end − scheduled time at the start
   - actual run time = actual time at the end − actual time at the start
3. **Find the road distance.** Take the route's path from GTFS (`shapes.txt`), place both stops on that path, and
   measure the distance *along the road* between them: 760 m. (Not the straight line, which would be shorter.)
4. **Compute the speeds.**
   - timetable speed = distance ÷ scheduled run time
   - real speed = distance ÷ actual run time

What this one trip already shows:

- **mit → hynes**: the timetable assumes 27.6 km/h; the bus did 15.7 km/h in morning traffic. Using the timetable
  speed, gtfs2emis would **underestimate** pollution on this stretch.
- **Melwa → Nubian (last segment)**: the timetable assumes 3.2 km/h — walking pace — because MBTA adds spare
  minutes (*padding*) at the end of each trip so late buses can still finish on time. The bus actually drove 24.8
  km/h. gtfs2emis would **overestimate** pollution here.

AI 1 must learn both effects. The segment table makes them visible for every trip, every day, for four years.

---

## 5. The pipeline: the steps the code performs

For each month, `src/ai1/segments.py` runs the steps below (function names in brackets).

```
 MBTA monthly CSV ──► 1. read & tidy ──► 2. fix renamed timepoints ──► 3. pick the GTFS feed for each day
                                                                              │
          ┌───────────────────────────────────────────────────────────────────┘
          ▼
 4. drop timepoints that are not GTFS stops ──► 5. pair timepoints into segments ──► 6. road distances
                                                                                         │
          ┌──────────────────────────────────────────────────────────────────────────────┘
          ▼
 7. speeds, hour, day type, flags ──► 8. cleaning (each rule counted) ──► 9. save Parquet + cleaning log
```

| Step | What happens | Where |
|---|---|---|
| 1. Read & tidy | Read only the needed columns; turn times into *seconds after midnight of the service day* (so 00:30 the next night = 88,200 s and run times across midnight still work); drop rows without a trip id; drop duplicate rows; drop trips that list the same stop at the same scheduled time twice (conflicting times — almost all on 9 Dec 2024, a broken day in MBTA's file) | `mbta.read_month` |
| 2. Renamed timepoints | Replace old timepoint names with their current name (e.g. `dudly` → `nubn`) | `mbta.canonical_timepoints` |
| 3. Feed per day | Find which GTFS version was valid on each service date | `gtfs.feed_for_dates` |
| 4. Non-GTFS timepoints | Remove timepoints whose stop does not exist in that day's GTFS (see 6.2) | `segments.drop_stops_not_in_gtfs` |
| 5. Pair into segments | Within each trip, pair each timepoint with the next one; compute scheduled and actual run times | `segments.make_segments` |
| 6. Distances | Measure the road distance of every segment on the GTFS map (see below) | `segments.attach_distances`, `gtfs.pattern_distances` |
| 7. Derived columns | Speeds, speed factor, hour, day type, `segment_id`, flags | `segments.add_derived` |
| 8. Cleaning | Remove unusable rows, counting how many each rule removes | `segments.clean` |
| 9. Save | One Parquet file per month, with the fingerprints (SHA-256 hashes) of the raw files it came from | `segments.build_month`, `common.provenance.write_parquet` |

### How the distance is measured (step 6) — the hardest part

**Idea:** a bus route in GTFS is a line drawn on the map (a *shape*). To get the road distance between two stops:
place both stops on the line, then measure along the line from the first to the second.

**Doing it efficiently.** Most trips of a route follow the same sequence of timepoint stops. We call such a
sequence a **trip pattern** (e.g. route 1 inbound: Harvard → maput → … → Nubian). There are about 700 patterns
per month but over 2 million segments, so distances are computed **once per pattern per GTFS version** and then
copied to every trip with that pattern. Results are cached in `data/interim/ai1_phase1_1/pattern_distances_v3/`.

**Choosing the right line.** A route can have several shapes (main route, short trips, variants). The code tries,
in this order, and stops at the first that fits:

| Method (`dist_method`) | Which shape is used |
|---|---|
| `stop_sequence` | A shape of the same route and direction whose GTFS trips serve exactly these stops in this order (most common shape first). Used for 99.6% of segments. |
| `stop_sequence_other_route` | A shape of *another* bus route that serves these stops in order. Needed because MBTA files some combined services under one route (e.g. "62/76 via Hanscom" is GTFS route 627 but appears as route 62). |
| `geometric` | Any shape of the route and direction that passes within 60 m of every stop, in the right order. |
| `pairwise` | No shape fits the whole trip (e.g. a few trips run past the end of the normal route), so each segment is measured on its own; segments that fit nowhere get no distance. |

**Placing stops on the line, in order.** The simple approach — "find the closest point of the line to the stop" —
fails on **loop routes**, where the trip starts and ends at the same stop: the closest point could be the end of
the line for the first stop. The code instead places all stops of the trip *in order*: each stop must come after
the previous one along the line, and among the positions allowed it chooses those closest to the stops (a small
*dynamic programming* search, in `gtfs.project_in_order`). A stop more than 60 m from the line is treated as not on
it.

---

## 6. Problems found while building it, and the fixes

### 6.1 Routes change over time → use the map valid on each day

The route 1 path in 2022 is not exactly the path in 2025 (detours, moved stops, new streets). Using one GTFS
version for all four years would give wrong distances on some days. So each service date uses the GTFS version
valid that day (`feed_exact = True`). The 424 versions are about 6 GB.

While some versions are not yet downloaded, the code uses the **nearest available version in time** and marks the
row `feed_exact = False`. Re-running with `--force` after the download replaces those months with exact ones.

### 6.2 Some timepoints are not real stops → drop them and join their neighbours

Route 111 records times at `tobin` and `ruthf` — points **on the Tobin Bridge**. They are not GTFS stops, so they
have no location on the map. The Silver Line has similar points in the Ted Williams Tunnel. Also, some real stops
got new ids between GTFS versions (e.g. Wonderland).

Fix: remove such timepoints; their two neighbours then form one longer segment. For example, Chelsea → bridge →
bridge → Charlestown becomes **Chelsea → Charlestown** (4.3 km). The column `merged_tps` says how many timepoints
were absorbed (2 here). This is also what gtfs2emis needs later, since it only knows GTFS stops.

### 6.3 Timepoints were renamed → a rename table

`dudly` became `nubn` when Dudley Square was renamed Nubian Square (March 2022). Without a fix, "Melwa → dudly"
(2022) and "Melwa → nubn" (2024) would look like two different roads, and the model would lose the history of that
segment. The code found 13 renames in the data automatically (`mbta.derive_timepoint_aliases`) and stores them in
`src/ai1/timepoint_aliases.csv`:

| Old name | New name | Since | Note |
|---|---|---|---|
| `dudly` | `nubn` | 2022-03 | Dudley → Nubian, 3 stops |
| `rvmcg` | `logan` | 2022-12 | |
| `buchb` | `waite` | 2023-07 | only at 2 of 4 stops — so renames are stored per stop |
| `sull` | `sllwr` | 2025-06 | Sullivan, 6 stops |
| `wondw` | `fell` | 2022-08 | stop 19 only; to be confirmed |

### 6.4 Combined routes and odd route ids

- Some route 62 trips are really GTFS route 627 ("62/76 via Hanscom") → solved by `stop_sequence_other_route`.
- `746_` in the MBTA data is GTFS route `746` (Silver Line Way) → the trailing `_` is removed.
- Routes 191–194 and 600 do not exist in GTFS; most of their segments still get a distance from other routes'
  shapes that serve the same stops.

Effect on one month (March 2024, all routes): segments without a distance fell from 7,537 to 131.

---

## 7. Cleaning rules

Applied in this order; the number of rows each rule removes is saved in `cleaning_log.parquet` per route and
month, so nothing is removed silently.

| # | Rule | Why |
|---|---|---|
| — | Timepoint rows without a trip id, duplicate rows, timepoints not in GTFS | Cannot be placed in a trip or on the map |
| — | Trips listing the same stop at the same scheduled time twice | Two conflicting actual times; no way to tell which is right (9 Dec 2024 has every timepoint twice) |
| 1 | Missing actual time at either end of the segment | No real run time → no real speed. The main loss (~8%): the bus tracker missed the bus |
| 2 | Scheduled or actual run time ≤ 0 | Impossible |
| 3 | No distance | Cannot compute a speed |
| 4 | Shorter than 100 m | Same limit as gtfs2emis `transport_model()`; times too short to be reliable |
| 5 | Real speed below 2 or above 80 km/h | Same limits as gtfs2emis; outside them it is a recording error |

Some things are **flagged, not removed**, because later phases decide what to do with them: 1-minute scheduled
segments (`sched_1min`, unreliable because the timetable is in whole minutes), timetable speed outside 2–80 km/h
(`tt_kmh_out_of_range`), and Silver Line routes (`silver_line`, poor coverage).

---

## 8. The output table, column by column

File: `data/interim/ai1_phase1_1/<name>/month=YYYY-MM/segments.parquet`, where `<name>` is `segments_sample5` (5 routes)
or `segments` (all routes).

| Column | Meaning |
|---|---|
| `segment_id` | Name of the stretch of road: `route|direction|from timepoint|to timepoint`, e.g. `1|1|Melwa|nubn`. The same as in the hand-off contract with the R worker. |
| `service_date`, `day_type`, `hour` | The day; Weekday / Saturday / Sunday; scheduled hour of departure (0–23) |
| `route_id`, `gtfs_route_id`, `direction_id` | Route as in the MBTA data (`01`), as in GTFS (`1`); 0 = outbound, 1 = inbound |
| `half_trip_id`, `seg_idx`, `n_timepoints` | The trip; position of the segment in the trip (0 = first); number of timepoints the trip has |
| `merged_tps` | Timepoints removed inside this segment (section 6.2); usually 0 |
| `from_tp`, `to_tp`, `from_stop`, `to_stop` | Timepoint names and GTFS stop ids at both ends |
| `is_first`, `is_last` | First segment of the trip; last segment of the trip (the padded one) |
| `sched_dep_s`, `act_dep_s` | Scheduled and actual departure from the first timepoint, in seconds after midnight of the service day |
| `sched_run_s`, `act_run_s` | Scheduled and actual run time of the segment, seconds |
| `dist_m` | Road distance along the GTFS shape, metres |
| `tt_kmh`, `obs_kmh` | Timetable speed and real (observed) speed, km/h |
| `speed_factor` | `sched_run_s ÷ act_run_s` = real speed ÷ timetable speed. Below 1: slower than the timetable |
| `n_stops_between` | Number of ordinary stops between the two timepoints (a useful feature for Phase 1.2) |
| `sched_1min`, `tt_kmh_out_of_range`, `silver_line` | Flags (section 7) |
| `feed`, `feed_exact` | GTFS version used for the distance; whether it is the version valid that day |
| `shape_id`, `dist_method` | Which shape gave the distance, and how it was chosen (section 5) |

Other outputs in the same folder:
- `cleaning_log.parquet` — rows removed by each rule, per route and month
- `no_distance_reasons.parquet` — why segments got no distance

---

## 9. Results so far (5-route sample)

> **Superseded:** final numbers for all routes and the rebuilt sample are in `docs/A1_phase1_1.md`.

Routes 1, 28, 39, 66, 111, January 2022 – December 2025. **Preliminary:** most dates still use the nearest GTFS
version, not the exact one; numbers will change slightly after the full download.

**Cleaning funnel**

| Step | Rows | Share |
|---|---|---|
| Timepoint rows in the raw files | 16,185,788 | |
| Timepoints dropped (not in GTFS, mostly route 111's bridge) | 1,021,452 | 6.3% of rows |
| Segments built | 13,497,091 | 100% |
| Removed: missing actual time | 1,062,447 | 7.9% |
| Removed: impossible time | 8,602 | 0.1% |
| Removed: no distance | 1,316 | 0.01% |
| Removed: speed outside 2–80 km/h | 25,984 | 0.2% |
| **Segments kept** | **12,398,742** | **91.9%** |

**Are the distances right?**
- Road distance is never shorter than the straight-line distance (that would be impossible). Typical ratio 1.05;
  routes with detours (route 39 around Back Bay) reach about 2.
- 99.6% of segments got their distance from a GTFS trip that serves exactly the same stops.

**What the speeds say** (road distance; *factor* = real speed ÷ timetable speed)

| Year | Mid-route timetable | Mid-route real | Mid-route factor | Last segment timetable | Last segment real | Last segment factor |
|---|---|---|---|---|---|---|
| 2022 | 16.8 km/h | 15.4 km/h | 0.915 | 9.3 km/h | 16.3 km/h | 1.76 |
| 2023 | 16.7 | 15.0 | 0.897 | 9.1 | 16.0 | 1.75 |
| 2024 | 16.0 | 14.5 | 0.905 | 10.3 | 16.5 | 1.61 |
| 2025 | 14.9 | 14.1 | 0.948 | 9.8 | 16.9 | 1.74 |

In words:
- Mid-route, buses are about 5–10% slower than the timetable every year.
- On the last segment, buses are about 70% faster than the timetable — the padding.
- In 2025 the timetable speed dropped (16.0 → 14.9 km/h) much more than the real speed (14.5 → 14.1): MBTA added
  running time to its timetables. The factor moved towards 1 because the *timetable* changed, not the buses. This
  confirms the Phase 1.0 advice to predict real travel time/speed rather than the factor.
- These agree with Phase 1.0, which is a good sign the table is correct. (Phase 1.0's last-segment factor was 1.52
  because it removed factors above 5; Phase 1.1 cleans by speed instead, which keeps genuine fast runs such as
  378 m in 55 s.)

**All routes, one month (test run, March 2024)**

| | Value |
|---|---|
| Segments built | 1.90 M |
| Segments kept | 1.72 M (90.9%) |
| Segments without a distance | 131 |
| Road distance shorter than straight line | 0 cases |
| Mid-route factor / last-segment factor | 0.88 / 1.73 (Phase 1.0: ≈ 0.92 / 1.5) |
| Run time / memory | about 9 s / 2.8 GB |

**Open issue:** on a rare route 66 variant (273 trips), the segment `brkvl` → `school` measures 5.5× its
straight-line distance. It was measured on a nearest GTFS version, not the exact one; check it again after the
rebuild on exact versions (checks notebook, section 3).

---

## 10. Where the code lives, and why it is in `.py` files

### 10.1 The files

| File | Role |
|---|---|
| `src/ai1/mbta.py` | Reads the MBTA monthly CSVs; converts times; finds and applies timepoint renames |
| `src/ai1/gtfs.py` | Everything about GTFS: which version is valid on which date, downloading, loading, choosing shapes, measuring distances |
| `src/ai1/segments.py` | The main recipe (section 5): builds and cleans the segment table, one month at a time; command-line entry point |
| `src/ai1/timepoint_aliases.csv` | The rename table (section 6.3) |
| `src/common/provenance.py` | Saves Parquet files with the fingerprints of the raw files they came from |
| `tests/test_ai1_segments.py` | Automatic checks of the tricky parts (loop routes, times after midnight, feed lookup, segment pairing) |
| `notebooks/phase1.1/ai1_phase1_1_checks.ipynb` | Looks at the result: cleaning funnel, distance quality, speeds, flags |

### 10.2 Why `.py` files and not a notebook

Notebooks are great for **looking** at data; `.py` files are better for **producing** data that other steps depend
on. Phase 1.1 is a production step, for these reasons:

1. **Other phases reuse it.** Phase 1.2 (features), Phase 2 (model), Phase 3.1 (plugging speeds into gtfs2emis)
   and the platform's batch job all need the same functions — e.g. the distance code is needed again in Phase 3.1
   to map gtfs2emis road pieces to our segments. Code in a `.py` file can be imported anywhere
   (`from src.ai1 import gtfs`); code inside a notebook cannot, so it ends up copy-pasted, and the copies drift
   apart.
2. **One command rebuilds everything.** `python -m src.ai1.segments` processes 48 months, skips months already
   built, and can run in the background for an hour while downloads finish. Notebooks depend on running cells in
   the right order, and a restarted kernel loses everything.
3. **It can be tested.** The loop-route and midnight logic is easy to get subtly wrong; `tests/` checks it
   automatically every time the code changes. Notebooks cannot be tested this way.
4. **Git works properly.** A `.py` change shows as a few readable lines in git. A notebook is JSON with outputs
   and images inside; diffs are unreadable and files get large.
5. **The implementation plan asks for it:** "one Python project, one data layout", with the platform later running
   the models as a service (FastAPI), which needs importable code.

**Notebooks are still used** — for checking and exploring. The checks notebook *imports* the `.py` code and only
looks at results. The usual pattern: **build in `.py`, look in notebooks.** Section 12 shows how to use the
functions step by step from a notebook.

---

## 11. How to run it

From the project folder, with the virtual environment (`venv/bin/python`, or `source venv/bin/activate` first):

```bash
python -m src.ai1.gtfs download          # download GTFS versions (one per season first, then all 424); resumable
python -m src.ai1.segments --sample      # 5 routes, all months   → data/interim/ai1_phase1_1/segments_sample5/
python -m src.ai1.segments               # all routes, all months → data/interim/ai1_phase1_1/segments/
python -m src.ai1.segments --months 2024-03 --routes 01 28    # any subset
python -m src.ai1.segments --sample --force                   # rebuild months already built
python -m src.ai1.mbta                   # regenerate the timepoint rename table
python -m pytest tests/                  # run the automatic checks
```

Speed: about 2 seconds per month for the 5 routes, about 10 seconds per month for all routes (more the first time,
while distances are computed and cached). Memory: up to about 3 GB.

---

## 12. Explore it yourself in a notebook

You can run each step by hand to see what it does. In a notebook inside `notebooks/` (the first cell makes the
project importable):

```python
import sys; sys.path.insert(0, "../..")      # the project folder
import polars as pl
from src.ai1 import mbta, gtfs, segments

# Step 1: read one month (only route 1, to keep it small)
files = mbta.month_files()
rows, log = mbta.read_month(files["2024-03"], routes=["01"])
print(log)                     # how many rows were read / dropped
rows.head(10)                  # one row per timepoint

# Steps 2-4: renames, feed per day, drop non-GTFS timepoints
rows = mbta.canonical_timepoints(rows)
rows = rows.join(gtfs.feed_for_dates(rows["service_date"]), on="service_date")
rows = segments.drop_stops_not_in_gtfs(rows)

# Step 5: pair timepoints into segments
seg = segments.make_segments(rows)
seg.head(10)                   # one row per trip per segment, with run times but no distance yet

# Steps 6-7: distances and speeds
seg = segments.add_derived(segments.attach_distances(seg))
seg.select("segment_id", "hour", "dist_m", "sched_run_s", "act_run_s", "tt_kmh", "obs_kmh", "is_last").head(10)
```

Reading the finished table:

```python
s = pl.scan_parquet("../../data/interim/ai1_phase1_1/segments_sample5/month=*/segments.parquet",
                    hive_partitioning=True)

# average timetable vs real speed by hour, weekdays, mid-route, route 1
(s.filter(pl.col("route_id") == "01", ~pl.col("is_last"), pl.col("day_type") == "Weekday")
  .group_by("hour")
  .agg(timetable_kmh=pl.col("dist_m").sum() / pl.col("sched_run_s").sum() * 3.6,
       real_kmh=pl.col("dist_m").sum() / pl.col("act_run_s").sum() * 3.6,
       trips=pl.len())
  .sort("hour").collect())
```

---

## 13. Status and what comes next

### 13.1 Status on 1 Dec 2026: Phase 1.1 complete

- All 424 GTFS versions downloaded; every date is measured on its own version (`feed_exact` = 100%).
- **All routes built:** 84.1 M segments, 157 routes, 48 months (`data/interim/ai1_phase1_1/segments/`).
- **5-route sample rebuilt** on exact versions: 12.4 M segments (`segments_sample5/`), ready for the proof of concept.
- Checks run on both tables. Found and fixed: a broken day in MBTA's data (9 Dec 2024, every timepoint listed twice —
  new cleaning rule and unit test) and an integer overflow in the checks notebook. The route 66 "5.5×" segment is a
  real Boston Marathon detour.
- Report with all final numbers: **`docs/A1_phase1_1.md`**.
- Leftover test folders deleted; code committed (9 unit tests passing).

### 13.2 The plan after Phase 1.1

| Step | What | When (plan) |
|---|---|---|
| ~~Finish 1.1~~ | Done 1 Dec (see 13.1 and `docs/A1_phase1_1.md`) | by 20 Dec |
| Proof of concept | Baseline model on the 5-route sample (historical average per segment, day type and hour vs. the timetable) | 10 Dec |
| Phase 1.2 | Add features that help predict speed: calendar (holidays, school term), weather (NOAA, Boston Logan), road type (OpenStreetMap), recent behaviour on the segment | Dec |
| Phase 2 | Baselines B0 (timetable) and B1 (history), then the LightGBM model with a 10th–90th percentile range; train 2022 – mid 2024, validate late 2024, test 2025 | Dec – Feb |

Open points to agree with the supervisor (from Phase 1.0, still valid): predict travel time/speed rather than the
factor; how to treat the padded last segment; whether 2025 is comparable enough to be the test year; what to do
with the Silver Line.

---

## 14. Glossary

| Term | Meaning |
|---|---|
| **GTFS** | General Transit Feed Specification: the standard file format for timetables, stops and route paths |
| **GTFS feed / version** | One published set of GTFS files; MBTA publishes a new one several times a month |
| **Timepoint** | A key stop where MBTA records the bus's times (7–11 per trip) |
| **Segment** | The road between two consecutive timepoints of a trip |
| **Last segment** | The segment that ends at the trip's final timepoint; its scheduled time contains padding |
| **Padding** | Extra minutes MBTA adds at the end of a trip so late buses can still finish on time |
| **Shape** | The path of a route drawn as a line of points on the map (`shapes.txt`) |
| **Trip pattern** | The ordered list of timepoint stops a trip visits; trips with the same pattern share distances |
| **Road distance** | Distance measured along the shape, as the bus drives — longer than the straight line |
| **Timetable speed** | distance ÷ scheduled run time — what gtfs2emis uses today |
| **Real (observed) speed** | distance ÷ actual run time — what AI 1 will learn to predict |
| **Speed factor** | real speed ÷ timetable speed (= scheduled time ÷ actual time). 0.9 = 10% slower than scheduled |
| **Time-weighted factor** | total scheduled time ÷ total actual time over many segments: the factor of the average speed |
| **Service day** | MBTA's operating day, about 02:00 to 01:59 the next morning |
| **Parquet** | A compressed column-based file format for tables; much faster and smaller than CSV |
| **Provenance / SHA-256** | A fingerprint of each raw file stored inside each output, so any result can be traced and rebuilt |
| **Cache** | Saved intermediate results (pattern distances) so they are not recomputed every run |
| **Dynamic programming** | A method that finds the best combination step by step; here, the best in-order positions of stops on a shape |
