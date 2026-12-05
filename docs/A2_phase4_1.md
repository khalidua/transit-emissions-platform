# AI Pipeline 2 — Phase 4.1 Report: The Agency-Year Panel

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24CSAI)
**Pipeline:** AI 2 — Emissions outlook (agency-year bus CO₂ forecast, 1–2 years ahead)
**Phase:** 4.1 — Build the panel (planned Nov – Dec 2026)
**Author:** Omar Hazem
**Date:** 5 Dec 2026
**Code:** `src/ntd/panel.py` (`python -m src.ntd.panel`), tests in `tests/test_ntd_panel.py`
**Input:** the Phase 4.0 interim tables `data/interim/ntd/*.parquet` (`python -m src.ntd.io`), see `docs/A2_phase4_0.md`

---

## 1. Summary

**Status: panel built.** One table, one row per bus agency per report year (2015–2025), with:
- the target: tailpipe CO₂ from reported fuel
- revenue miles and CO₂ per revenue mile
- fleet features, commuter-bus columns
- cleaning flags and series-break markers

Every row is kept; rows that fail a cleaning rule carry their reason and are excluded from modelling.

| | Count |
|---|---|
| Agency-years in the panel | 4,605 (478 bus agencies) |
| **Usable agency-years** | **4,385 from 456 agencies (99.4% of the CO₂)** |
| Agencies with ≥ 7 consecutive usable years | 379 |
| Agencies with all 11 years usable in a row | **333** |
| Usable agencies in 2025 by size | 199 with 10–50 buses · 149 with 51–250 · 55 with > 250 |

**National totals match the Phase 4.0 report exactly** (5.11 Mt CO₂ in 2015 → 4.14 Mt in 2021 → 4.49 Mt in 2025),
and so does the MBTA worked example. The panel is ready for Phase 5 (success criteria, baselines, models).

---

## 2. How the panel is built

| Part | Rule | Source |
|---|---|---|
| Keys | NTD ID × report year | — |
| Bus | Modes **MB + RB**, directly operated and purchased transportation **added together** | Fuel & Energy, TS2.1, vehicle inventory |
| Commuter bus | Mode **CB** in separate columns (`cb_co2_t`, `cb_vrm`); never mixed into the target | Same |
| **Target** | **Tailpipe CO₂ (t)** = diesel × 10.21 + gasoline × 8.78 + LPG × 5.68 + CNG × 6.73 (per GGE) + biodiesel × 9.45 + other fuel × 10.21, in kg per gallon | EPA GHG Emission Factors (Apr 2022) |
| Electricity, hydrogen | Zero tailpipe CO₂; kWh / kg kept as columns | — |
| Miles | **TS2.1 vehicle revenue miles (VRM)**; also revenue hours, peak vehicles and trips | TS2.1 |
| **Intensity** | **kg CO₂ per revenue mile** | — |
| Fleet | Weighted by active vehicles, MB + RB, a record shared by several modes counted once: active buses, average age, average length, shares of diesel / hybrid / CNG / battery-electric / gasoline, **share of buses built in the last year**, share with no manufacture year | Revenue Vehicle Inventory |

Implausible inventory values are ignored rather than used:
- manufacture years before 1950 or after the report year + 1
- vehicle lengths outside 15–70 ft (e.g. 932 ft)

The fleet features are present for 99.8% of usable rows.

---

## 3. Cleaning

Each rule is logged (`data/interim/ai2_phase4_1/cleaning_log.csv`). Flagged rows stay in the panel with their reasons
(`exclusion_reasons`) and are excluded from modelling; nothing is silently repaired.

| Rule | Kind | Agency-years | Share of CO₂ |
|---|---|---|---|
| No revenue miles (TS2.1) | exclude | 0 | 0% |
| No active buses in the inventory | exclude | 2 | 0% |
| **Fewer than 10 active buses** | exclude | 202 | 0.12% |
| **CO₂ per revenue mile > 8 kg** | exclude | 6 | 0.31% |
| **CO₂ per revenue mile < 0.5 kg** (not for electric fleets) | exclude | 3 | 0.00% |
| **Isolated spike**: intensity differs from **both** neighbouring years by more than ×1.6 (not for electric fleets) | exclude | 11 | 0.18% |
| Fleet-mix jump: hybrid, CNG or battery-electric share changes by > 30 points in one year | warning only | 48 | 0.73% |
| Fuel value marked questionable by NTD | warning only | 4 | 0.07% |
| COVID year (2020–2021) | flag | 831 | 16.5% |
| **Usable** | result | **4,385** | **99.4%** |

**The rules catch the known errors from Phase 4.0 (appendix A):**
- Chicago Transit Authority 2015: 0.003 kg per mile (16,427 gal of diesel instead of ~16.6 M)
- Santa Clara VTA 2015: 0.12
- City of Pasadena 2018: 0.32
- City of Maple Grove 2020: 469 kg per mile (revenue-miles typo)
- Washington County 2015: 23.9
- Jefferson Transit 2021: 11.2
- LA DOT 2015–2017: 8.9–9.0 (CNG at about 2 miles per gallon equivalent; suspicious)

**And they keep what is real:**
- Battery-electric fleets (Antelope Valley, Anaheim: near-zero tailpipe CO₂) are exempt from the low-intensity rules.
- Small-vehicle fleets with a **steady** 0.7–1.0 kg per mile across many years (e.g. MetroWest RTA, Fayette County,
  Fort Lauderdale) are kept. A first version of the rule used 1.0 as the lower limit and wrongly excluded 20 such
  agency-years; all genuine typos sit far below 0.5.

**Fleet-mix jumps** are warnings, not exclusions: they are usually relabelled fuel types in the inventory, not real
fleet changes. Example: MBTA shows 0% hybrid in 2019 and 40% in 2020.

---

## 4. Series breaks (mergers and reporting changes)

Phase 4.0 found likely mergers by matching the data: one agency stops reporting the year before another starts, in
the same state. They are not confirmed externally, so they are **marked as series breaks, not summed**. A model never
learns across a break, and a merged agency is not mistaken for a brand-new one.

| Event | Agencies |
|---|---|
| Merger: South Central Transit Authority (PA), 2017 | Red Rose Transit Authority + Berks Area RTA (last year 2016) |
| Merger: rabbittransit / Susquehanna RTA (PA), 2023 | Capital Area Transit + Central Pennsylvania TA (last year 2022) |
| Merger: Stanislaus Regional Transit Authority (CA), 2022 | Modesto Area Express (last year 2021) |
| Merger: RTA of Central Maryland, 2022 | County of Howard (last year 2021) |
| Merger: Tulare County RTA (CA), 2022 | City of Tulare (last year 2021) |
| Reporting change | Sound Transit (fuel reported by contractors before 2024); Kern Regional Transit (fuel in 2024 only) |

A new **series segment** also starts after any missing year. 15 agencies have more than one segment. Each agency's
**longest run of consecutive usable years within one segment** is stored (`longest_usable_run`):

| Longest usable run | Agencies |
|---|---|
| 0 years | 22 |
| 1–2 | 34 |
| 3–4 | 20 |
| 5–6 | 23 |
| 7–10 | 46 |
| **11 (all years)** | **333** |

---

## 5. Cross-checks

**National totals** (usable and all rows; `national_totals.csv`) reproduce the Phase 4.0 report:

| Year | Agencies | CO₂ (Mt) | CO₂ usable (Mt) | Revenue miles (M) |
|---|---|---|---|---|
| 2015 | 428 | 5.11 | 5.06 | 1,763 |
| 2017 | 428 | 5.19 | 5.13 | 1,808 |
| 2019 | 416 | 5.04 | 5.03 | 1,847 |
| 2020 | 416 | 4.38 | 4.37 | 1,702 |
| 2021 | 415 | 4.14 | 4.11 | 1,653 |
| 2023 | 411 | 4.28 | 4.22 | 1,692 |
| 2025 | 415 | 4.49 | 4.48 | 1,784 |

**MBTA (NTD ID 10003)** matches the Phase 4.0 table row by row: CO₂ falls from 84.9 kt (2015) to 57.9 kt (2025) while
revenue miles stay at 22–24 M, so intensity falls from 3.67 to 2.58 kg per mile. All 11 years are usable; the 2020
hybrid relabelling is flagged as a warning.

**Typical intensity is falling steadily:** the median usable agency went from 2.45 kg CO₂ per revenue mile (2015) to
2.10 (2025). This is the fleet-renewal effect the CO₂-per-mile model is meant to learn.

**BTS Table 4-16 cross-check (from the plan): pending.** The Bureau of Transportation Statistics website refuses
automated downloads (HTTP 403). The table needs to be downloaded by hand and compared with the national totals above.

---

## 6. Open points

| # | Point | Status |
|---|---|---|
| 1 | **CNG unit**: gasoline or diesel gallon equivalents? | **Still open.** The NTD reporting manual was not found online. A search result suggests BTS converts NTD CNG gallons at 138,700 Btu per gallon, which is close to a diesel gallon's energy, but this could not be verified (BTS blocks automated access). Default stays GGE; `co2_dge_t` holds the DGE alternative (+3.5% national CO₂ in 2024, +12.5% for a CNG-only agency). It does not affect AI 2's forecast error (a constant factor per agency) but would matter for any comparison with gtfs2emis. |
| 2 | Mergers | Marked as series breaks; confirm with agency sources before summing predecessors |
| 3 | BTS Table 4-16 | Manual download needed |
| 4 | "Other fuel" = renewable diesel | Assumption kept (diesel factor); inventory descriptions could confirm it |

---

## 7. Outputs

| File (`data/interim/ai2_phase4_1/`) | Content |
|---|---|
| `agency_year_panel.parquet` | The panel: 4,605 rows, every flag, `usable`, `exclusion_reasons`, `segment`, `longest_usable_run`; input hashes in the Parquet metadata |
| `cleaning_log.csv` | Rows and CO₂ share caught by each rule |
| `flagged_rows.csv` | Every excluded agency-year with its reasons |
| `national_totals.csv` | Yearly totals (all and usable) |
| `mbta.csv` | MBTA worked example |

Rebuild: `python -m src.ntd.io` (interim tables), then `python -m src.ntd.panel`. Tests: `python -m pytest tests/`.

---

## 8. Next: Phase 5

1. **Phase 5.0, success criteria** (frozen before modelling, like AI 1's Phase 2.0): 1-year-ahead MAPE ≥ 10% lower
   than the best of N0 / N1 / N2, averaged over the 2023–2025 backtest windows; 80% range covering 75–85%; errors by
   agency size and fuel mix.
2. **Phase 5.1, baselines:** N0 (same as last year), N1 (straight-line trend per agency), N2 (revenue-miles trend ×
   intensity trend), run as rolling backtests within series segments.
3. **Phase 5.2–5.3, models:** miles model × CO₂-per-mile model (regularised linear regression, then LightGBM).
