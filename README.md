# transit-emissions-platform
A web-based transportation analytics and decision-support platform for estimating public transit emissions using GTFS data, comparing fleet scenarios, and supporting sustainable mobility planning.

## AI 1 — Phase 1.1: the segment table

One row per MBTA bus trip per timepoint-to-timepoint segment, with scheduled and observed run time, road
distance along the GTFS shape, speeds and flags. Built from `data/raw/` (never edited) into
`data/interim/ai1_phase1_1/` (one Parquet per month; raw-file SHA-256 hashes in the Parquet metadata).

```bash
python -m src.ai1.gtfs download          # MBTA GTFS archive feeds (one per service rating first, then all 424)
python -m src.ai1.segments --sample      # proof of concept: routes 1, 28, 39, 66, 111, all months
python -m src.ai1.segments               # all routes, all months (skips months already built; --force rebuilds)
python -m pytest tests/                  # unit tests (projection on loop routes, midnight, feed lookup)
```

Then open `notebooks/phase1.1/ai1_phase1_1_checks.ipynb` (set `NAME`) for the cleaning funnel and quality checks.

- **Feed per date**: each service date uses the GTFS feed valid that day. If it has not been downloaded yet, the
  nearest feed in time is used and `feed_exact = False`; rebuild with `--force` once all feeds are on disk.
- **Distances**: timepoint stops are projected in order onto the shape of the GTFS trips that serve them
  (correct on loop routes). `dist_method` records how a distance was found.
- **Timepoints not in GTFS** (Tobin Bridge, Ted Williams Tunnel, stop ids that changed) are dropped and their
  neighbouring segments merged (`merged_tps`).
- **Renamed timepoints** (`dudly` → `nubn`, …) are mapped to their current name with
  `src/ai1/timepoint_aliases.csv` (regenerate: `python -m src.ai1.mbta`), so `segment_id` stays stable over time.
- **Cleaning** (each rule logged in `cleaning_log.parquet`): trips that list the same stop at the same scheduled time
  twice (conflicting times; almost all on 2024-12-09), missing actual time, non-positive time, no distance,
  shorter than 100 m, observed speed outside 2–80 km/h.
- **Report:** `docs/A1_phase1_1.md`.

## AI 1 — Phase 2.2: full network test, average-time models and effect on CO₂

The package `src/ai1/phase2_2/` tests AI 1 on all routes that are not held out, trains the versions that predict the average
time, and measures the effect on emissions with gtfs2emis 0.2.0. It needs the Phase 1.2 feature table.

```bash
python -m src.ai1.phase2_2.prep                       # lagged inputs, one route at a time (about 5 min)
python -m src.ai1.phase2_2.matrix
python -m src.ai1.phase2_2.train 0 7 30 90 180        # 12 models, about 1.5 h; split the ages over two processes to save time
python -m src.ai1.phase2_2.freeze                     # locks the choices before the test
python -m src.ai1.phase2_2.score 0 1 --validation-check && python -m src.ai1.phase2_2.report --validation-check
python -m src.ai1.phase2_2.score 0 1 && python -m src.ai1.phase2_2.report
python -m src.ai1.phase2_2.average_time train 0 90    # then: average_time history, average_time no-history
python -m src.ai1.phase2_2.co2 fleet && Rscript src/ai1/phase2_2/co2_factors.R && python -m src.ai1.phase2_2.co2 test
```

**Clock correction (26 Dec 2026).** MBTA's times for June – December 2024 are 5 hours ahead of Boston time. `src/ai1/mbta.py`
corrects them and stops the build if a day's clock looks shifted. Segment and feature tables built before this change must
be rebuilt (Phase 1.1 and 1.2 steps with `--force`), or built next to the old ones with `--name segments_v2`; then set
`AI1_FEATURE_TABLE=segments_v2`, and `AI1_PHASE2_2_OUT` to a new output folder, for the commands above.

The rules written before each test are in `src/ai1/phase2_2/plans/`, with the locked choices and model hashes in
`selection_2025_test_corrected.json` (before the clock correction: `selection_2025_test.json`). A rerun gives the same main models; the average-time models match up to rounding.
**The 2025 test has been used: do not tune on it.** On a machine with little free RAM, run each step under a cap (see the
proof of concept below) and keep the output folder on disk, not in a RAM-backed `/tmp`. Report: `docs/A1_phase2_2_full_network_and_co2.md`.

## AI 1 — Phase 2.0: success criteria (frozen before training)

`src/ai1/eval_spec.json` fixes the split (train 2022–Jun 2024, validation Jul–Dec 2024, test 2025 scored once), the 29
held-out routes for the no-history test, the baselines (B0 timetable, B1 time, B1 ratio, B2), the metrics
(`src/ai1/metrics.py`), the reporting groups and the targets (e.g. ≥ 10% lower MAE than B1 time). Phase 2 code reads
its settings from this file; `load_spec()` refuses an edited spec (SHA-256 fingerprint). Report:
`docs/A1_phase2_0_success_criteria.md`.

```bash
python -m src.ai1.eval_spec        # rebuild the spec (refuses to overwrite a frozen spec with different content)
```

## AI 1 — Phase 1.2: features

```bash
pip install holidays osmium scipy
python -m src.ai1.weather              # Logan airport hourly weather (IEM archive of the METAR reports)
# OpenStreetMap: put massachusetts-YYYYMMDD.osm.pbf (download.geofabrik.de) in data/raw/osm/
python -m src.ai1.osm_features         # road features per segment id (OSM)          [--sample for 5 routes]
python -m src.ai1.features             # feature table -> data/features/ai1/segments/ [--sample]
python -m src.ai1.feature_check        # ablation on the 5-route sample
```

Groups: calendar (holidays, school days, Marathon), weather (hourly), segment (stops, route type), road (OSM road
class, lanes, speed limit, bus lanes, signals), recent behaviour (same segment over the previous 28 / 7 days, only days
before the trip). Sample, test 2025: 56.5 s MAE per segment trip, −34% vs the timetable, −12% vs the historical
travel-time lookup. Report: `docs/A1_phase1_2.md`.

## AI 1 — Proof of concept: baselines and a first speed model (5-route sample)

```bash
pip install lightgbm nbconvert
python -m src.ai1.poc        # B0/B1/B2 baselines + LightGBM quantile model; train 2022–Jun 2024, val Jul–Dec 2024, test 2025
```

Results go to `data/interim/ai1_poc/segments_sample5/`; the demo notebook `notebooks/poc/ai1_poc.ipynb` reads them.
Test 2025: timetable 85.7 s MAE per segment trip, historical travel-time lookup 64.0 s, LightGBM 62.4 s (−27%);
the 10th–90th range holds 81% of real trips. Report: `docs/A1_poc.md`. On a machine with little free RAM, run it
under a cap: `systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0 venv/bin/python -m src.ai1.poc`.
