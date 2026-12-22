# Emission factors and batch-processing validation

These results extend the [December 20 integration experiments](../README.md). They address emission-factor compatibility, mixed-fuel calculations, partitioning and process resource limits. The benchmark estimates running tailpipe emissions for hypothetical fleets using MBTA schedules.

## Recorded results, December 22, 2026

The tables in this document were recovered from the recorded investigation summary. The original execution archive, catalogue, and detailed logs are currently unavailable in this checkout. The reproduction scripts here were reconstructed from the documented methods. Only the standalone synthetic missing-speed check has been executed again for this publication.

### MOVES compatibility

The investigation compared the installed `gtfs2emis` 0.2.0 factor database against the package's MOVES lookup API across 16 speed intervals.

| Metric | Recorded result |
|---|---:|
| Database combinations | 12,384 |
| Verified usable combinations | 8,870 |
| Verified usable CO₂ combinations | 511 |
| Individual factor comparisons | 141,920 |
| Numerical mismatches | 0 |

The API accepts reference years 2010–2020, while the bundled database covers 2015–2022. The tested overlap is 2015–2020, subject to the vehicle, fuel and pollutant combination. Generate compatible choices from the installed package at build time and validate them again before calculations.

### Mixed fuels

The six-trip benchmark used hypothetical diesel and CNG profiles. The package's combined results were compared with activity-weighted independent single-fuel results, including reversed profile order.

| Fleet composition | Estimated running CO₂ (kg) |
|---|---:|
| 100% diesel, model year 2015 | 56.07 |
| 50% diesel / 50% CNG, both 2015 | 65.06 |
| 70% diesel / 30% CNG, both 2015 | 61.46 |
| 50% diesel 2015 / 50% CNG 2018 | 63.92 |
| 70% diesel 2015 / 30% CNG 2018 | 60.78 |

Eight mixed-fuel tests passed. The recorded maximum absolute segment difference was approximately 2.3 × 10⁻¹³ g. These results relate to the tested configurations and package version. The integrated mixed-fleet workflow still requires verification.

### Partitioning and missing speeds

| Metric | 2,600-trip batches | 1,700-trip batches |
|---|---:|---:|
| Batches | 6 | 9 |
| Trips | 14,693 | 14,693 |
| Segments | 380,243 | 380,243 |
| Missing speeds at fill stage | 0 | 0 |

The recorded differences in distance, speed, timestamps and emissions were zero. The fleet used a 70/30 diesel/CNG mix.

A separate controlled experiment used 12,000 segments, with 2,591 missing speeds. Independent batch estimation changed all 2,591 missing positions relative to the whole-workload calculation. Fixed-speed replacement and a two-pass aggregation both preserved consistency across partitions. The first pass aggregates known distance and travel time by shape, and the second applies the resulting speed to missing positions. This guards against partition-dependent assumptions.

### 9,000-trip stress retest

Three earlier trials lost an R process; the cause remains undetermined. A later monitored retest used an AMD EPYC 9V74 environment with nine logical CPUs, 9.73 GiB RAM, two R processes, a 4 GB virtual memory limit per process, R 4.5.2 and `gtfs2emis` 0.2.0.

| Metric | Recorded result |
|---|---:|
| Eligible trip definitions, all service calendars | 139,015 |
| Segments | 3,792,622 |
| Batches completed | 16/16 |
| Elapsed time | 301.26 s |
| Peak RAM, worker 1 | 2.83 GiB |
| Peak RAM, worker 2 | 2.81 GiB |
| Recorded out-of-memory kills | 0 |
| Unexpected terminations | 0 |
| Numerical mismatches against smaller batches | 0 |

The archive digest, processor model and R version differed from the earlier failed runs. This supports feasibility for the tested workload without establishing the original failure cause or a universal batch limit. The reference service-day configuration remains at 2,600 trips per batch.

### Dataset qualification

The fixed December 16, 2026 benchmark was originally selected from an archived feed whose declared reliability window ended December 9. A later feed declaring coverage for December 16 contained the same 14,693 active trip IDs. Service dates outside a feed's declared coverage should be flagged. A full-calendar stress run includes trip definitions across calendars and must not be interpreted as one day of service.

## Reproduction

Use the software versions and data-acquisition procedure in the [repository README](../../README.md). Keep MBTA datasets and generated segment files locally. The original private archive is required to reproduce its exact hashes and logs. A replacement feed must be identified by its own digest and date coverage.

From the repository root, run the independent synthetic check using base R:

```sh
Rscript experiments/round2/missing_speed.R
```

The [local execution record](missing_speed.txt) reports the environment and results of the reconstructed synthetic check.

With `gtfs2emis` 0.2.0 and its pinned dependencies, run the reconstructed package checks. The sample is generated by `poc/prepare.py` as part of the normal demo preparation.

```sh
mkdir -p poc/.runtime/round2
Rscript experiments/round2/catalogue.R poc/.runtime/round2/compatibility.json
Rscript experiments/round2/mixed_fuel.R poc/data/sample.zip
```

Use the existing [network protocol](../protocol.md) for the 2,600-trip integrated benchmark. The independent partitioning script below can evaluate alternative batch sizes for the same service or all calendars. Each run writes local segment records and aggregate output; use the comparison command with two corresponding outputs. Timing includes the independent R calculations and local file exchange, and is not directly interchangeable with the integrated API benchmark or the historical monitored retest.

```sh
Rscript experiments/round2/batches.R poc/data/day.zip day 2600 2 poc/.runtime/round2/day2600
Rscript experiments/round2/batches.R poc/data/day.zip day 1700 2 poc/.runtime/round2/day1700
Rscript experiments/round2/compare_batches.R poc/.runtime/round2/day2600 poc/.runtime/round2/day1700
```

Use `all` in place of `day` for an all-calendar workload, with 4,500 and 9,000 trips per batch, on a suitable host. Record the feed digest, elapsed time, per-process memory peaks, configured limits and termination diagnostics for each test. These reconstructed benchmark scripts do not reproduce the historical monitoring harness.
