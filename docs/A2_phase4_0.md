# AI Pipeline 2 — Phase 4.0 Report: NTD Data Inventory and Go/No-Go

**Project:** Data-Driven Public Transportation Emissions Analytics and Decision Support Platform (24DSAI)
**Pipeline:** AI 2 — Emissions outlook (agency-year bus CO₂ forecast)
**Phase:** 4.0 — Data inventory and go/no-go (planned Nov 2026)
**Author:** Omar Hazem
**Date:** 21 Nov 2026 (revision 2: full year-by-year tables, coverage, mergers, all decisions)
**Code:**
- `src/ntd/io.py` — loads and harmonises every NTD file into `data/interim/ntd/*.parquet` (shared with AI 3)
- `notebooks/ai2_phase4_0_inventory.ipynb` — the checks in this report, with charts

---

## 1. Summary

**Verdict: GO — full-model design.** The implementation plan expected bus fuel data to start in 2022 (3–4 years, which
would force the "reduced design"). In fact NTD publishes the same *Fuel and Energy* table for every report year from
**2015 to 2025**, in the same layout. Most agencies therefore have **11 years** of bus fuel history, which is enough for
the full design: forecasts 1–2 years ahead tested on several rolling backtest windows, with 3 years ahead if the backtest
supports it.

| Go criterion | Result | Met? |
|---|---|---|
| Years of bus fuel per agency (7+ → full model) | **409 of 478** bus agencies have 7+ years; **363 have all 11** (2015–2025) | ✅ |
| Old and new fuel tables join | 2015–2021 workbooks and 2022–2025 portal CSVs share one schema; no break at 2021→2022 | ✅ |
| Fuel joins to service and fleet data | 99.8–100% of bus agency-years found in TS2.1 (revenue miles) and in the vehicle inventory | ✅ |
| Report year 2025 released | Yes — fuel, vehicle inventory and TS2.1 all include 2025 | ✅ |
| Enough rows to model | **4,403** clean agency-years (fuel + miles + fleet, ≥ 10 buses) from 456 agencies | ✅ |
| Coverage of US bus service | Fuel-reporting agencies drive **90–91%** of all US bus revenue miles | ✅ |

**Consequences for AI 2 (Phase 4.1 onward):**
1. Use the **full design**: miles model × intensity model, 1- and 2-year horizons, 3 years only if the backtest supports it.
2. Target = **tailpipe CO₂ including biodiesel and "other fuel"** (renewable diesel), because agencies move the same
   gallons between these columns from year to year.
3. Use **revenue miles from TS2.1** (1991–2025) as the miles series. The fuel table's own miles serve only as a cross-check.
4. Clean with an **intensity rule** (kg CO₂ per revenue mile) plus a year-over-year jump rule, exempting
   battery-electric fleets. Together they catch typos such as Chicago 2015.
5. **Link merged agencies** (at least 5 likely mergers found) so their history is not cut short.
6. Decide the **CNG unit** (gasoline vs. diesel gallon equivalent) from the NTD Policy Manual. It moves national CO₂ by 3.6%.
7. AI 2 covers **Full Reporters only** (agencies with more than 30 vehicles, or with rail). Small and rural agencies never report fuel.

---

## 2. Background

### 2.1 What AI 2 is for
gtfs2emis estimates the emissions of one timetable at one moment, so it cannot say anything about future years. AI 2
fills that gap. For an agency such as MBTA it forecasts the yearly bus CO₂ for the next 1–2 years, with a range. The
platform's *Emissions outlook* page then shows: reported history → AI 2 forecast with its range → scenario lines (for
example "old diesel buses replaced by electric ones"), which come from gtfs2emis runs.

AI 2 learns from **hundreds of US agencies at once**, one row per agency per year, because a single agency has too few
years to learn from. The plan splits the forecast into two parts that are easier to explain:

> **CO₂ = miles driven × CO₂ per mile**

Miles follow service decisions (more or fewer routes); CO₂ per mile ("intensity") follows fleet renewal (hybrids,
CNG, electric buses). Each part gets its own model, and the two forecasts are multiplied.

### 2.2 Why Phase 4.0 exists
How far ahead AI 2 can forecast, and how it can be tested, depends on how many years of history exist. The plan's rule:
**7+ years of fuel data per agency → full model; 3–4 years → reduced design.** Phase 4.0 counts the years and checks
that the data can be trusted before any modelling starts.

### 2.3 Where the real CO₂ comes from
Every US transit agency that receives federal money reports to the **National Transit Database (NTD)** each year: the
fuel its vehicles burned, the miles they drove and the vehicles it owns. CO₂ is almost exactly fuel burned × a fixed
factor (1 gallon of diesel → 10.21 kg CO₂), so reported fuel gives a real, measured CO₂ value per agency per year.
This is the value AI 2 forecasts.

### 2.4 Key terms

| Term | Meaning |
|---|---|
| **NTD ID** | Five-digit agency number (MBTA = 10003). Used to join all tables. |
| **Report year** | The agency's fiscal year the data describes. |
| **Mode** | Type of service. **MB** = bus, **RB** = bus rapid transit, **CB** = commuter bus, **DR** = demand response (dial-a-ride), **TB** = trolleybus. AI 2 "bus" = MB + RB. |
| **TOS** (type of service) | **DO** = directly operated by the agency, **PT** = purchased transportation (a contractor). Both are combined. |
| **Full / Reduced / Rural Reporter** | Full Reporters (more than 30 vehicles, or rail) file the detailed report, including fuel. Reduced and Rural Reporters do not report fuel. |
| **VOMS** | Vehicles operated in maximum service: the number of vehicles running at the busiest time of the year. |
| **VRM** | Vehicle revenue miles: miles driven while carrying passengers. Excludes trips to and from the garage ("deadhead"). |
| **Fuel miles** | Miles reported in the fuel table per fuel type; meant to be all miles, including deadhead. |
| **Intensity** | kg CO₂ per mile. Here mostly per revenue mile. |
| **GGE / DGE** | Gasoline / diesel gallon equivalent: the amount of natural gas with the same energy as one gallon of gasoline (123.57 cubic feet) or diesel (~139 cubic feet). |
| **TS2.1** | NTD's "Service Data and Operating Expenses Time Series by Mode": VOMS, VRM, hours and trips per agency × mode × TOS, 1991–2025. |
| **Revenue Vehicle Inventory (RVI)** | List of every fleet of vehicles each agency owns: vehicle type, fuel type, manufacture year, length, active count. |
| **Backtest** | Pretend it is an earlier year, train only on data up to then, forecast the next years, and compare with what really happened. |
| **MAPE** | Mean absolute percentage error: the average forecast error as a percentage of the true value. |
| **N0 / N1 / N2** | The plan's baselines: N0 = same as last year, N1 = straight-line trend per agency, N2 = miles trend × intensity trend. |

---

## 3. Data on disk

| Dataset | Files | Years | Size | Role |
|---|---|---|---|---|
| NTD Fuel and Energy | 7 Excel workbooks (2015–2021; 2019 inside a zip) + per-mode CSV `8ehq-7his` (2022–2025) | 2015–2025 | ~1,250 rows/year (agency × mode × TOS) | Fuel → CO₂ (the target) |
| NTD Fuel and Energy, agency totals | CSV `wwem-ata9` (2022–2025) | 2022–2025 | ~525 rows/year | Not used: same data as the per-mode table, without the mode split |
| NTD Revenue Vehicle Inventory | 11 Excel workbooks | 2015–2025 | 17k–36k fleet records/year | Fleet age and fuel mix |
| NTD TS2.1 Service Data | 2025 release (2015–2025) + archive (1991–2014) | 1991–2025 | ~5,000–5,700 agency × mode × TOS rows | Revenue miles (VRM), hours, VOMS, trips |

All files are under `data/raw/` and were not modified. SHA-256 hashes of every raw file are stored in the Parquet
metadata of each interim table and listed in `data/interim/ai2_phase4_0/raw_file_hashes.csv`.

### 3.1 Rows and agencies per year

| Year | Fuel rows | Fuel agencies (all modes) | Inventory fleet records | Inventory agencies | TS2.1 rows with VRM | TS2.1 agencies |
|---|---|---|---|---|---|---|
| 2015 | 1,238 | 533 | 16,997 | 950 | 3,517 | 2,138 |
| 2016 | 1,251 | 535 | 17,401 | 1,030 | 3,680 | 2,220 |
| 2017 | 1,253 | 536 | 16,821 | 1,035 | 3,705 | 2,225 |
| 2018 | 1,244 | 529 | 18,572 | 1,042 | 3,693 | 2,204 |
| 2019 | 1,236 | 520 | 18,887 | 1,024 | 3,677 | 2,181 |
| 2020 | 1,316 | 523 | 19,221 | 1,043 | 3,711 | 2,212 |
| 2021 | 1,315 | 528 | 19,353 | 1,057 | 3,648 | 2,219 |
| 2022 | 1,267 | 527 | 33,787 | 2,766 | 3,661 | 2,205 |
| 2023 | 1,237 | 521 | 34,294 | 2,654 | 3,672 | 2,200 |
| 2024 | 1,255 | 524 | 35,218 | 2,666 | 3,726 | 2,238 |
| 2025 | 1,259 | 524 | 35,625 | 2,644 | 3,753 | 2,238 |

TS2.1 also covers 1991–2014 (462 agencies with service in 1991, rising to 2,112 in 2014). From 2022 the vehicle
inventory also includes Rural and Reduced Asset reporters, so its agency count jumps from about 1,050 to about 2,700.
This does not affect AI 2, because only fuel-reporting agencies are used.

---

## 4. Method

| # | Check | How |
|---|---|---|
| 1 | Year labels | Each fuel file's `Mode VOMS` (peak vehicles per agency × mode × TOS) compared with TS2.1 VOMS for the same year and for the years either side. |
| 2 | Schema | Every year's columns mapped to one canonical set (`diesel_gal`, `cng_gal`, …, `miles_diesel`, …) and checked for presence per year. |
| 3 | Coverage | Which agencies report fuel, and what share of national bus miles they drive. |
| 4 | Years of fuel | Bus = MB + RB, DO and PT combined. An agency-year counts if any bus fuel or electricity is reported. CB is kept separate. |
| 5 | Joins | Bus agency-years matched to TS2.1 (VRM > 0) and to the inventory (active MB/RB vehicles > 0). |
| 6 | Units and continuity | Miles per gallon by fuel; year-over-year CO₂ change per agency; fuel-table miles vs. TS2.1 revenue miles; out-of-range intensities. |
| 7 | Fleet features | Average age and fuel-mix shares from the inventory, per year. |
| 8 | MBTA worked example | NTD ID 10003, all years. |

### 4.1 How the files were combined (`src/ntd/io.py`)

- **Fuel and Energy**: the Excel workbooks have three column blocks ("Fuel/Energy Used", "Miles Traveled by Vehicles
  Fueled by", "Miles per Gallon/kWh"), each followed by a "Questionable" flag column. The CSVs use names such as
  `diesel_gal`, `diesel` (miles) and `diesel_mpg`. Both are mapped to `<fuel>_<unit>`, `miles_<fuel>`, `mpg_<fuel>` and
  `<column>_flag`. NTD IDs are normalised to five-character strings (`1` → `00001`).
- **Vehicle inventory**: column names differ by year (`5 Digit NTD ID` vs. `NTD ID`, `Mode` + `TOS` vs. `Modes`). From
  2018 one fleet record can serve several modes (`DR/DO, MB/DO`); such records are repeated once per mode with a
  `n_modes` count, and deduplicated per agency-year when counting buses.
- **TS2.1**: one sheet per measure (VOMS, VRM, VRH, UPT) with one column per year. Both files are turned into one long
  table: agency × mode × TOS × year.

### 4.2 CO₂ factors

| Fuel | Factor | Source / note |
|---|---|---|
| Diesel | 10.21 kg/gal | EPA, Emission Factors for GHG Inventories (April 2022) |
| Gasoline | 8.78 kg/gal | EPA |
| LPG (propane) | 5.68 kg/gal | EPA |
| CNG | 0.05444 kg/scf × 123.57 scf/GGE = **6.73 kg/GGE** | EPA factor; GGE size from DOE AFDC. Unit still open (section 5.9) |
| Biodiesel (B100) | 9.45 kg/gal | EPA; biogenic, but included in tailpipe CO₂ (section 8) |
| Other fuel | 10.21 kg/gal | **Assumption**: for buses it is mostly renewable diesel |
| Electricity, hydrogen | 0 tailpipe | Kept as kWh / kg columns; grid CO₂ is a separate, optional line |

---

## 5. Results

### 5.1 Every file is the year its folder says

Share of agency × mode × TOS rows whose `Mode VOMS` equals TS2.1 VOMS:

| Report year | TS2.1 year − 1 | **TS2.1 same year** | TS2.1 year + 1 |
|---|---|---|---|
| 2015 | 47.9% | **100%** | 48.3% |
| 2016 | 47.8% | **100%** | 50.1% |
| 2017 | 49.7% | **100%** | 47.9% |
| 2018 | 47.9% | **100%** | 43.3% |
| 2019 | 43.2% | **100%** | 46.8% |
| 2020 | 46.0% | **100%** | 27.5% |
| 2021 | 28.0% | **100%** | 37.4% |
| 2022 | 36.8% | **100%** | 39.5% |
| 2023 | 40.4% | **100%** | 42.2% |
| 2024 | 42.1% | **100%** | 42.4% |
| 2025 | 42.4% | **100%** | — |

The 2022–2025 CSVs also contain a `report_year` column, which matches the folder in 100% of rows.

### 5.2 The schema is stable; small differences are handled

Columns present per report year (yes = present):

| Column | 2015–2019 | 2020 | 2021 | 2022–2024 | 2025 |
|---|---|---|---|---|---|
| Diesel, gasoline, LPG, CNG, biodiesel, other fuel (gal) | yes | yes | yes | yes | yes |
| Electric propulsion, electric battery (kWh) | yes | yes | yes | yes | yes |
| Miles by fuel | yes | yes | yes | yes | yes |
| Hydrogen (kg) and hydrogen miles | — | — | — | yes | yes |
| Dual-fuel miles | — | — | — | — | yes |
| Reporter type | yes | **—** | yes | yes | yes |

| Difference | Years | Handling |
|---|---|---|
| Hydrogen reported separately | 2022+ | Own column, zero tailpipe CO₂ (246–570 t H₂ per year nationally) |
| Dual-fuel miles column | 2025 | Added to total fuel miles |
| `Reporter Type` missing | 2020 | Not needed: all fuel rows in other years are Full Reporters |
| Zeros written as blanks | 2022+ CSVs | Blank = 0 when summing |
| Questionable columns (`…_1`) repeat the value instead of a Q/W flag | 2022 CSV | Only non-numeric flags (Q = questionable, W = waived) kept |
| MPG columns mostly blank | 2023+ CSVs | MPG recomputed from gallons and miles |
| Questionable flags | all | Rare: 0.7% of rows in 2015, 0% from 2019 |

### 5.3 Who reports fuel: Full Reporters, 90% of US bus miles

Only **Full Reporters** report fuel (every fuel row 2015–2024 is a Full Reporter; 6 of 1,259 rows in 2025 are Reduced
Reporters). Full Reporters are agencies with more than 30 vehicles, or with rail service.

| Year | Agencies with bus service in TS2.1 | Agencies reporting bus fuel | Their share of US bus revenue miles |
|---|---|---|---|
| 2015 | 1,097 | 428 | 91.3% |
| 2017 | 1,186 | 428 | 90.7% |
| 2019 | 1,186 | 416 | 90.5% |
| 2021 | 1,140 | 415 | 90.9% |
| 2023 | 1,156 | 411 | 90.1% |
| 2025 | 1,154 | 415 | 90.7% |

**What this means:** only about a third of agencies report fuel, but they run about 90% of all US bus service. AI 2
can forecast medium and large agencies; it cannot be trained on, or validated for, small and rural agencies.

### 5.4 Years of bus fuel per agency — the go/no-go count

![Years of fuel per agency](figures/ai2_01_years_per_agency.png)

| Years with bus fuel (2015–2025) | Agencies | Share | Share of 2025 bus CO₂ |
|---|---|---|---|
| 1–2 | 36 | 7.5% | 1.4% |
| 3–4 | 20 | 4.2% | 0.7% |
| 5–6 | 13 | 2.7% | 0.2% |
| 7–10 | 46 | 9.6% | 1.5% |
| **11 (all)** | **363** | **75.9%** | **96.3%** |
| **Total** | **478** | | |

- **409** agencies have 7+ years; **403** of them have 7+ *consecutive* years.
- **376** agencies report in both 2015 and 2025; 363 of them in every year in between (13 have gaps).
- Agencies reporting bus fuel per year: 428 (2015), 430, 428, 422, 416, 416, 415, 407, 411, 417, 415 (2025).
- After joining service and fleet data and setting aside agency-years with fewer than 10 active buses (202
  agency-years, 4.4%, holding 0.1% of CO₂): **4,403 agency-years from 456 agencies; 393 agencies have 7+ usable years.**

**Size of agencies in 2025** (active MB+RB buses, 414 agencies with fleet data): ≤ 10 buses: 16 · 11–50: 194 ·
51–250: 149 · more than 250: 55.

### 5.5 Short histories: new agencies, ended agencies and likely mergers

Most of the 69 agencies with fewer than 7 years are small. The largest ones fall into three groups:

**Likely mergers**: one agency stops reporting in the same state the year before another starts. NTD gives the merged
agency a new ID, so its history looks short although the service existed all along.

| New agency (ID, first fuel year) | Agencies that stop just before (ID, last fuel year) | Note |
|---|---|---|
| South Central Transit Authority, PA (30202, 2017) | Red Rose Transit Authority (30018, 2016), Berks Area RTA (30024, 2016) | Lancaster + Reading |
| Susquehanna RTA, dba rabbittransit, PA (30206, 2023) | Capital Area Transit, Harrisburg (30014, 2022); Central Pennsylvania TA (30027, 2022) | |
| Stanislaus Regional Transit Authority, CA (90306, 2022) | Modesto Area Express (90007, 2021) | |
| Regional Transportation Agency of Central Maryland (30205, 2022) | County of Howard (30048, 2021) | |
| Tulare County Regional Transit Agency, CA (90310, 2022) | City of Tulare, Tulare InterModal Express (90244, 2021) | |

These are matches in the data, not yet confirmed against news or NTD notes. Phase 4.1 should confirm them, then
either sum the predecessors into the new agency or flag the break.

**Reporting changes**: Sound Transit (00040) has bus service in TS2.1 since 2005 but reports bus fuel only from
2024 (earlier its contractors, such as King County Metro, reported the fuel). County of Kern (91059) has service since
2007 and fuel only in 2024. LACMTA – Small Operators (90166) reports only 2015.

**Agencies that stopped**: for example Centro of Oneida (2015 only), New York City DOT (2015–2016), Rides Mass Transit
District (fuel until 2022, service until 2025).

Full list: `data/interim/ai2_phase4_0/years_of_fuel_per_agency.csv`.

### 5.6 Joins: fuel, service and fleet line up

| Year | Bus agency-years with fuel | Found in TS2.1 (VRM > 0) | Found in inventory (active buses > 0) | All three | Fewer than 10 buses |
|---|---|---|---|---|---|
| 2015 | 428 | 428 | 428 | 428 | 26 |
| 2016 | 430 | 430 | 429 | 429 | 27 |
| 2017 | 428 | 428 | 428 | 428 | 22 |
| 2018 | 422 | 422 | 422 | 422 | 18 |
| 2019 | 416 | 416 | 416 | 416 | 20 |
| 2020 | 416 | 416 | 416 | 416 | 18 |
| 2021 | 415 | 415 | 415 | 415 | 15 |
| 2022 | 407 | 407 | 407 | 407 | 11 |
| 2023 | 411 | 411 | 411 | 411 | 17 |
| 2024 | 417 | 417 | 417 | 417 | 16 |
| 2025 | 415 | 415 | 414 | 414 | 12 |

### 5.7 National totals (fuel-reporting bus agencies, MB + RB)

![National bus fuel](figures/ai2_03_national_bus_fuel.png)

| Year | Agencies | CO₂ (Mt) | of which biodiesel | of which other fuel | Diesel (M gal) | Biodiesel (M gal) | CNG (M GGE) | Gasoline (M gal) | Other fuel (M gal) | LPG (M gal) | Battery (GWh) | Overhead wire (GWh) | Revenue miles (M) | Active buses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2015 | 428 | 5.11 | 0.38 | 0.12 | 343.7 | 39.8 | 147.9 | 8.3 | 11.5 | 7.6 | 3.0 | 9.8 | 1,763 | 60,323 |
| 2016 | 430 | 5.30 | 0.38 | 0.11 | 356.6 | 39.7 | 158.1 | 8.0 | 10.8 | 6.4 | 5.3 | 9.9 | 1,793 | 60,511 |
| 2017 | 428 | 5.19 | 0.32 | 0.05 | 354.4 | 34.2 | 160.5 | 8.8 | 5.1 | 6.1 | 7.2 | 8.7 | 1,808 | 60,917 |
| 2018 | 422 | 5.06 | 0.44 | 0.03 | 329.3 | 46.5 | 168.3 | 9.3 | 2.9 | 2.3 | 9.9 | 8.7 | 1,825 | 60,303 |
| 2019 | 416 | 5.04 | 0.37 | 0.02 | 330.2 | 38.7 | 176.8 | 9.3 | 2.0 | 1.8 | 23.4 | 6.8 | 1,847 | 60,850 |
| 2020 | 416 | 4.38 | 0.29 | 0.01 | 283.8 | 30.5 | 163.2 | 8.5 | 1.5 | 1.4 | 28.3 | 11.6 | 1,702 | 59,991 |
| 2021 | 415 | 4.14 | 0.25 | 0.01 | 268.1 | 26.6 | 158.1 | 7.6 | 0.7 | 1.6 | 32.0 | 7.5 | 1,653 | 59,679 |
| 2022 | 407 | 4.16 | 0.24 | 0.00 | 269.2 | 25.0 | 163.3 | 7.7 | 0.1 | 1.8 | 47.7 | 2.4 | 1,670 | 58,276 |
| 2023 | 411 | 4.28 | 0.19 | 0.05 | 273.8 | 20.5 | 173.1 | 7.4 | 4.9 | 1.6 | 67.5 | 1.1 | 1,692 | 58,207 |
| 2024 | 417 | 4.39 | 0.20 | 0.07 | 274.9 | 20.7 | 183.1 | 8.6 | 7.2 | 1.4 | 86.2 | 0.0 | 1,738 | 58,246 |
| 2025 | 415 | 4.49 | 0.14 | 0.09 | 283.7 | 15.3 | 190.9 | 7.9 | 8.4 | 1.1 | 106.9 | 0.0 | 1,784 | 58,947 |

**What the table shows:**
- US bus CO₂ was about 5.1 Mt per year before COVID, fell to 4.1 Mt in 2021, and is recovering (4.5 Mt in 2025).
- Diesel is falling (344 → 284 M gal), CNG is rising (148 → 191 M GGE), and battery-electric energy grew 36-fold
  (3 → 107 GWh). Biodiesel is falling; "other fuel" fell to almost zero in 2022, then came back as renewable diesel.
- Revenue miles dropped 10% in 2020–2021 and are almost back to 2019 levels.
- The BTS Table 4-16 cross-check (national transit energy) is part of Phase 4.1.

### 5.8 No break between the old and new tables

Year-over-year change of bus CO₂ for the same agency in consecutive years:

| Year | Agencies | Median change | 10th percentile | 90th percentile | Jump > 50% | Jump > 2× |
|---|---|---|---|---|---|---|
| 2016 | 417 | +0.9% | −9.7% | +15.0% | 5.0% | 1.7% |
| 2017 | 421 | −0.5% | −10.2% | +11.9% | 4.0% | 1.2% |
| 2018 | 421 | 0.0% | −10.6% | +11.8% | 2.6% | 0.7% |
| 2019 | 412 | −1.0% | −11.5% | +11.5% | 2.2% | 1.0% |
| 2020 | 410 | **−11.1%** | −27.2% | +2.8% | 7.1% | 3.2% |
| 2021 | 410 | −3.5% | −22.8% | +11.6% | 5.4% | 2.9% |
| **2022 (format change)** | 402 | +0.5% | −13.8% | +18.7% | 5.2% | 2.5% |
| 2023 | 398 | +0.7% | −12.0% | +15.0% | 4.3% | 1.0% |
| 2024 | 405 | +2.2% | −10.2% | +17.6% | 2.7% | 1.0% |
| 2025 | 410 | +1.7% | −11.4% | +20.0% | 4.4% | 1.7% |

2022, the first year from the new data portal, looks like any normal year, so the old workbooks and the new CSVs can be
used as one series. **What this means for forecasting:** a typical agency's CO₂ changes by roughly ±10–20% from one year
to the next, and "same as last year" (N0) will be a strong baseline outside COVID. The 1–3% of agencies that more than
double or halve in a year are mostly data problems (section 6).

### 5.9 CNG is in gallon equivalents, but which kind is still open

![MPG](figures/ai2_02_mpg_cng_vs_diesel.png)

If CNG were reported in cubic feet, CNG buses would show about 0.03 miles per unit. Instead:

| Year | Diesel-only fleets: median mpg | CNG-only fleets: median miles per gallon equivalent | CNG-only agencies | Ratio |
|---|---|---|---|---|
| 2015 | 4.40 | 3.03 | 25 | 0.69 |
| 2016 | 4.47 | 3.10 | 29 | 0.69 |
| 2017 | 4.52 | 3.12 | 29 | 0.69 |
| 2018 | 4.49 | 3.14 | 30 | 0.70 |
| 2019 | 4.60 | 3.07 | 31 | 0.67 |
| 2020 | 4.68 | 3.26 | 33 | 0.70 |
| 2021 | 4.70 | 3.06 | 34 | 0.65 |
| 2022 | 4.67 | 3.25 | 36 | 0.70 |
| 2023 | 4.67 | 3.23 | 46 | 0.69 |
| 2024 | 4.71 | 3.34 | 46 | 0.71 |
| 2025 | 4.80 | 3.34 | 53 | 0.70 |

(Single-fuel fleet = more than 95% of its fuel is one type and it drives more than 100,000 miles on it.)

So the unit is a **gallon equivalent**, as the column header says ("gal equivalent"), and it did not change between
2015 and 2025. The data dictionary only says "gallons", and neither the dictionary nor the headers say whether the
gallon is gasoline (GGE, 123.6 scf) or diesel (DGE, ~139 scf). The data cannot settle it either: the CNG/diesel ratio
is 0.69 across fleets, and 0.85 within 756 agency-years that run both fuels. Both fit plausible engine efficiencies.

| Effect of choosing DGE instead of GGE | Size |
|---|---|
| National bus CO₂ (CNG = 28.5% of it in 2024) | +3.6% |
| A CNG-only agency | +12.5% |
| AI 2 forecast error (MAPE) | None: the factor is constant for each agency, so it scales history and forecast alike |
| AI 3 (gtfs2emis vs. reported CO₂) | Matters: it shifts the "real" value for CNG agencies |

Default: **GGE**, until the NTD Policy Manual confirms one or the other.

### 5.10 Miles: use TS2.1 revenue miles

TS2.1 has no *total* vehicle miles, only revenue miles. The fuel table's "miles travelled by vehicles fuelled by …"
should be total miles (revenue + deadhead) and so a bit higher than revenue miles.

| Year | Agencies | Fuel miles ÷ revenue miles: 10th pct | Median | 90th pct | Below 0.95 (impossible) | Above 2 |
|---|---|---|---|---|---|---|
| 2015 | 424 | 1.00 | 1.10 | 1.36 | 6.1% | 3.1% |
| 2016 | 424 | 0.99 | 1.10 | 1.37 | 6.6% | 3.1% |
| 2017 | 424 | 1.01 | 1.11 | 1.39 | 5.2% | 3.8% |
| 2018 | 416 | 0.91 | 1.09 | 1.26 | 13.0% | 1.4% |
| 2019 | 376 | 0.96 | 1.09 | 1.30 | 9.3% | 2.9% |
| 2020 | 413 | 0.94 | 1.10 | 1.32 | 11.4% | 3.6% |
| 2021 | 406 | 0.86 | 1.07 | 1.24 | 17.2% | 0.0% |
| 2022 | 399 | 0.85 | 1.05 | 1.22 | 19.0% | 1.0% |
| 2023 | 403 | 0.85 | 1.07 | 1.22 | 16.9% | 0.5% |
| 2024 | 407 | 0.86 | 1.07 | 1.22 | 17.4% | 0.7% |
| 2025 | 404 | 0.89 | 1.07 | 1.23 | 14.1% | 0.2% |

The typical agency drives 7–10% extra deadhead miles, which is realistic. But since 2018, 9–19% of agency-years report
*fewer* total miles than revenue miles, which is impossible. MBTA shows the problem (section 5.12): its fuel-table
miles drop from 25.3 M (2021) to 20.4 M (2023) and recover to 25.2 M (2025), while revenue miles stay at 22.0–22.7 M.
**Decision:** TS2.1 revenue miles are the miles series. They are consistent and go back to 1991, so intensity becomes
CO₂ per revenue mile.

### 5.11 Fleet features from the vehicle inventory

Averages over bus agencies (weighted per agency, not per bus):

| Year | Average fleet age (years) | Hybrid share | CNG share | Battery-electric share | Active buses with no manufacture year |
|---|---|---|---|---|---|
| 2015 | 7.2 | 7.6% | 14.1% | 0.2% | 1.2% |
| 2016 | 7.4 | 8.3% | 14.2% | 0.3% | 1.4% |
| 2017 | 7.5 | 8.8% | 14.6% | 0.6% | 1.1% |
| 2018 | 7.4 | 9.4% | 15.9% | 0.8% | 0.8% |
| 2019 | 7.3 | 9.5% | 17.3% | 1.3% | 1.0% |
| 2020 | 7.2 | 10.1% | 17.8% | 1.8% | 1.0% |
| 2021 | 7.3 | 10.0% | 18.8% | 2.4% | 1.0% |
| 2022 | 7.4 | 10.2% | 18.9% | 3.4% | 0.5% |
| 2023 | 7.5 | 9.7% | 19.7% | 4.3% | 0.8% |
| 2024 | 7.7 | 9.4% | 20.0% | 4.9% | 0.8% |
| 2025 | 7.8 | 9.1% | 21.1% | 5.7% | 0.8% |

The fleet features the plan asks for (age, hybrid / CNG / electric shares, fleet size) can be built for every year.
Fleets are slowly getting older, and the electric share is growing fast (0.2% → 5.7%). Two caveats:
- Fuel-type labels are sometimes reclassified. MBTA's inventory shows **no hybrids before 2019** and 40% in 2020,
  although its hybrid buses were in service earlier. Sudden fleet-mix jumps need a consistency rule.
- About 1% of active buses have no manufacture year; the average age ignores them.

### 5.12 MBTA worked example (NTD ID 10003)

![MBTA](figures/ai2_04_mbta.png)

| Year | Diesel (M gal) | Biodiesel (M gal) | CNG (M GGE) | Battery (MWh) | CO₂ (kt) | Revenue miles (M) | Fuel miles (M) | kg CO₂ / revenue mile | Active buses | Average age | Hybrid share | CNG share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2015 | 5.64 | 0 | 4.04 | 0 | 84.9 | 23.1 | 26.8 | 3.67 | 1,079 | 10.7 | 0% | 34% |
| 2016 | 5.46 | 0 | 4.14 | 0 | 83.8 | 24.2 | 26.7 | 3.47 | 1,065 | 11.7 | 0% | 32% |
| 2017 | 5.60 | 0 | 3.19 | 0 | 78.9 | 23.1 | 26.7 | 3.41 | 1,330 | 9.4 | 0% | 35% |
| 2018 | 5.95 | 0 | 1.84 | 0 | 73.3 | 22.6 | 26.4 | 3.24 | 991 | 9.2 | 0% | 15% |
| 2019 | **0.54** | **5.62** | 1.72 | 0 | 70.5 | 23.9 | 26.7 | 2.96 | 1,062 | 9.1 | 2% | 17% |
| 2020 | 5.28 | 0 | 1.76 | 149 | 66.0 | 22.0 | 25.4 | 3.01 | 1,167 | 8.0 | 40% | 15% |
| 2021 | 4.82 | 0 | 1.41 | 201 | 59.0 | 22.5 | 25.3 | 2.63 | 1,442 | 8.4 | 37% | 12% |
| 2022 | 4.92 | 0 | 1.43 | 192 | 60.0 | 22.6 | **21.0** | 2.66 | 1,213 | 8.4 | 44% | 14% |
| 2023 | 5.19 | 0 | 1.56 | 197 | 63.6 | 22.7 | **20.4** | 2.80 | 1,154 | 7.1 | 48% | 15% |
| 2024 | 5.09 | 0 | 1.57 | 37 | 62.5 | 22.0 | 23.4 | 2.84 | 1,328 | 7.3 | 55% | 13% |
| 2025 | 4.65 | 0 | 1.53 | 58 | 57.9 | 22.5 | 25.2 | 2.57 | 1,317 | 8.2 | 56% | 13% |

MBTA bus mode also reports 0–11.6 GWh of overhead-wire electricity (Silver Line dual-mode buses); its separate
trolleybus mode (TB) reported 1.7–4.8 GWh until 2022.

**What MBTA shows:**
- Bus CO₂ fell by about a third (85 → 58 kt) while revenue miles stayed flat (22–24 M). The whole drop is intensity
  (3.67 → 2.57 kg per mile), driven by CNG buses being retired and hybrids arriving. This is exactly the effect the
  miles × intensity split is meant to capture.
- 2019: MBTA reported 5.6 M gal under "bio-diesel" and only 0.5 M under "diesel"; every other year it is ~5 M diesel.
  Counting biodiesel in the target keeps 2019 on trend. Leaving it out would show a fake 75% drop.
- 2022–2023: fuel-table miles fall below revenue miles (miles by fuel 2022: diesel 17.1 M, CNG 3.7 M, other 0, versus
  20.1 M + 4.0 M + 1.1 M in 2020–21). This is why revenue miles are used.
- Inventory: hybrids appear only in 2019–2020 (reclassification), and 2017 shows 1,330 active buses against
  about 1,000–1,100 in the years either side.

---

## 6. Data problems found (input to Phase 4.1 cleaning)

| Problem | Example | Size | Rule for 4.1 |
|---|---|---|---|
| Diesel reported as biodiesel in some years | MBTA 2019 | Common; biodiesel 15–47 M gal per year nationally | Target includes biodiesel (9.45 kg/gal) |
| Renewable diesel reported as "Other Fuel" | TriMet 2023+, Community Transit 2024+ (100% of their bus fuel) | 2–3 agencies, rising (8.4 M gal in 2025) | Target includes other fuel at the diesel factor; track the "other" share |
| Typos and unit errors (too low) | Chicago Transit Authority 2015: 16,427 gal diesel (16.6 M in 2016); VTA San José 2015: 130,539 gal for 15 M miles | See appendix A | Intensity rule + year-over-year jump rule; repair from neighbouring years or drop |
| Too high | Maple Grove 2020 (2,024 revenue miles: miles typo); LA DOT 2015–17 (~9 kg/mile, CNG at 1.7–2 miles per GGE); Jefferson Transit 2021 | See appendix A | Same rules |
| Fully battery-electric fleets | Antelope Valley 2022+ (zero tailpipe CO₂) | Real, growing | Exempt from the intensity rule; electricity kept as its own line |
| Fuel-table miles below revenue miles | MBTA 2022–23 | 9–19% of agency-years since 2018 | Use TS2.1 revenue miles |
| Mergers and new IDs | Red Rose + Berks → SCTA (2017), section 5.5 | At least 5 cases | Link predecessors, or mark a break |
| Reporting moves between agencies | Sound Transit fuel from 2024 only | A few large cases | Flag; check contractors |
| Inventory fuel-type reclassification | MBTA hybrids appear in 2019–20 | Unknown | Flag or smooth sudden fleet-mix jumps |
| Vehicles shared across modes | "DR/DO, MB/DO" | 10–15% of bus fleet records from 2018 | Deduplicated per agency-year (done) |
| Inventory adds rural reporters | ~1,050 → ~2,700 agencies in 2022 | Does not touch fuel agencies | Join on fuel agencies only |
| Small agencies | Fewer than 10 active buses | 4.4% of agency-years, 0.1% of CO₂ | Set aside, as the plan says |
| Commuter bus (CB) | 119 agencies | 4.4% of bus + CB CO₂ in 2025 | Separate flag, as the plan says |
| COVID | 2020–2021 | Median −11% and −3.5% | COVID flag; report backtests with and without |

---

## 7. What this allows for AI 2

### 7.1 Backtest windows
Train on all years up to T (at least 3 training years), forecast year T + h:

| Horizon | Forecast origins | Number of windows | Windows whose target year is not 2020–21 |
|---|---|---|---|
| 1 year | 2017 … 2024 | 8 | 6 |
| 2 years | 2017 … 2023 | 7 | 5 |
| 3 years | 2017 … 2022 | 6 | 4 |

That is far more than the plan's fallback of "one or two windows". The miles model can additionally use TS2.1 revenue
miles back to **1991** (no fuel needed), which gives long service histories and earlier shocks (2008–09) to learn from.

### 7.2 Proposed Phase 5.0 success criteria for the SRS (by 26 Nov)
- 1-year-ahead MAPE on bus CO₂ at least **10% lower** than the best of N0 (last year), N1 (agency trend) and N2 (miles
  trend × intensity trend), averaged over the 2023, 2024 and 2025 backtest windows. COVID years are reported but not
  used for the criterion.
- The 80% range contains 75–85% of held-out agency-years.
- Errors reported separately by agency size (11–50, 51–250, more than 250 buses) and by fuel mix (diesel, CNG, mixed, electric).
- 2-year horizon reported; 3-year horizon only if it beats N0 and N1 on the backtest.

Agree the 10% figure with the supervisor. The year-over-year spread in section 5.8 suggests N0 will be hard to beat
by much at 1 year; the model's advantage should be larger at 2 years and for agencies whose fleets are changing.

---

## 8. Decisions made in this phase

| Decision | Choice | Reason |
|---|---|---|
| Bus definition | MB + RB, DO + PT combined; CB separate | As in the plan |
| CO₂ target | Tailpipe CO₂ = diesel + biodiesel + gasoline + LPG + CNG + other fuel, each × its factor | Agencies move the same gallons between diesel, biodiesel and other fuel |
| Biodiesel | Included at 9.45 kg/gal; fossil-only CO₂ kept as a side column | Physically emitted at the tailpipe; MBTA 2019 case |
| Other fuel | Included at 10.21 kg/gal (assumption) | Mostly renewable diesel for buses |
| Electricity and hydrogen | Zero tailpipe; kWh / kg kept as columns | As in the plan and the AI 3 doc |
| CNG unit | GGE (123.57 scf) | Default until NTD confirms; DGE as sensitivity |
| Miles series | TS2.1 revenue miles | Fuel-table miles unreliable since 2018 |
| Agency-year counts as "has fuel" | Any bus fuel or electricity reported | Battery-only fleets must count |
| Small agencies | Fewer than 10 active buses set aside | As in the plan; 0.1% of CO₂ |
| Missing values in 2022+ CSVs | Blank = 0 | NTD writes zeros as blanks |
| Questionable flags | Only Q/W text values | The 2022 CSV's flag columns repeat numbers |

---

## 9. Open questions

1. **CNG unit**: GGE or DGE? Look it up in the NTD Policy Manual (Fuel and Energy reporting section). Default GGE.
2. **Other fuel** = renewable diesel for all agencies? Check the inventory's "Other Fuel Description" column (2023+),
   and what the 11.5 M gal of "other fuel" in 2015–2016 was.
3. **Mergers**: confirm the five likely mergers in section 5.5 and look for more.
4. **Pre-2015 fuel data**: older "Energy Consumption" tables might add years before 2015. Not needed for the go decision;
   worth a look only if the 3-year horizon needs more history.
5. **AI 3 step 1** (same dates): match the 478 bus agencies to GTFS feeds (Mobility Database / Transitland). Not done here.

---

## 10. Files produced

| File | Content |
|---|---|
| `src/ntd/io.py` | Loaders for all NTD files; `python -m src.ntd.io` rebuilds the three interim tables |
| `data/interim/ntd/fuel_energy.parquet` | Fuel and Energy 2015–2025, one schema, 13,871 rows |
| `data/interim/ntd/vehicle_inventory.parquet` | Vehicle inventory 2015–2025, one row per fleet record × mode/TOS, 278,223 rows |
| `data/interim/ntd/service.parquet` | TS2.1 VOMS, VRM, VRH, UPT, 1991–2025, 191,636 rows |
| `data/interim/ai2_phase4_0/bus_agency_year_preview.parquet` | First bus agency-year table (fuel, CO₂, VRM, fleet): the starting point for 4.1 |
| `data/interim/ai2_phase4_0/years_of_fuel_per_agency.csv` | Years per agency (the go/no-go count) |
| `data/interim/ai2_phase4_0/mbta_history.csv` | MBTA worked example |
| `data/interim/ai2_phase4_0/year_label_check.csv`, `raw_file_hashes.csv`, `summary.json` | Section 5.1, hashes, summary numbers |
| `notebooks/ai2_phase4_0_inventory.ipynb` | All checks, executed, with charts |
| `docs/figures/ai2_0*.png` | Figures in this report |

Rebuild: `python -m src.ntd.io`, then run `notebooks/ai2_phase4_0_inventory.ipynb`.

---

## Appendix A — Agency-years with CO₂ per revenue mile outside 0.8–8 kg

37 agency-years (0.8%). A diesel bus is normally 2–3.5 kg per revenue mile. "Judgement" is a first assessment for Phase 4.1.

| NTD ID | Agency | Year | CO₂ (t) | Revenue miles | kg / mile | Battery-electric share | Judgement |
|---|---|---|---|---|---|---|---|
| 50066 | Chicago Transit Authority | 2015 | 168 | 52,277,748 | 0.003 | 0% | **Error**: diesel 16,427 gal (16.6 M in 2016) |
| 90013 | Santa Clara VTA | 2015 | 1,800 | 15,440,635 | 0.12 | 0% | **Error**: diesel far too low |
| 99424 | City of Pasadena | 2018 | 213 | 672,330 | 0.32 | 0% | Probably error |
| 40245 | Clay Transit | 2015 | 175 | 269,058 | 0.65 | 0% | Borderline (small fleet) |
| 40245 | Clay Transit | 2016 | 224 | 279,934 | 0.80 | 0% | Borderline |
| 44929 | City of Fort Lauderdale | 2023 | 116 | 156,380 | 0.74 | 0% | Borderline (small gasoline fleet) |
| 44929 | City of Fort Lauderdale | 2024 | 146 | 191,503 | 0.77 | 0% | Borderline |
| 44929 | City of Fort Lauderdale | 2025 | 151 | 231,075 | 0.65 | 0% | Borderline |
| 30087 | Fayette Area Coordinated Transportation | 2023 | 365 | 457,901 | 0.80 | 0% | Borderline |
| 50166 | Clermont Transportation Connection | 2021 | 84 | 116,578 | 0.72 | 0% | Borderline |
| 60038 | Lafayette Transit System | 2025 | 1,156 | 1,756,025 | 0.66 | 0% | Borderline |
| 60111 | Rio Metro Regional Transit District | 2021 | 110 | 141,089 | 0.78 | 0% | Borderline |
| 90201 | City of Turlock | 2017 | 124 | 199,824 | 0.62 | 0% | Borderline |
| 90244 | Tulare InterModal Express | 2021 | 417 | 563,934 | 0.74 | 0% | Borderline |
| 30111 | Washington County Transportation Authority | 2015 | 2,046 | 85,685 | 23.9 | 0% | **Error** (4 buses; fuel or miles wrong) |
| 50517 | City of Maple Grove | 2020 | 949 | 2,024 | 469 | 0% | **Error**: revenue miles typo |
| 60088 | Jefferson Transit | 2021 | 15,354 | 1,374,580 | 11.2 | 0% | Probably error |
| 90147 | LA DOT | 2015 | 46,303 | 5,212,344 | 8.9 | 0% | Suspicious: CNG at 2.0 miles per GGE |
| 90147 | LA DOT | 2016 | 47,369 | 5,258,747 | 9.0 | 0% | Suspicious |
| 90147 | LA DOT | 2017 | 45,929 | 5,087,739 | 9.0 | 1% | Suspicious |
| 90121 | Antelope Valley Transit Authority | 2020 | 1,770 | 2,318,380 | 0.76 | 95% | Real (electric) |
| 90121 | Antelope Valley Transit Authority | 2021 | 9 | 1,968,466 | 0.004 | 95% | Real (electric) |
| 90121 | Antelope Valley Transit Authority | 2022 | 0 | 2,149,561 | 0 | 100% | Real (electric) |
| 90121 | Antelope Valley Transit Authority | 2023 | 0 | 2,300,667 | 0 | 100% | Real (electric) |
| 90121 | Antelope Valley Transit Authority | 2024 | 0 | 2,298,366 | 0 | 100% | Real (electric) |
| 90121 | Antelope Valley Transit Authority | 2025 | 0 | 2,325,053 | 0 | 100% | Real (electric) |
| 90211 | Anaheim Regional Transportation | 2022 | 163 | 720,679 | 0.23 | 69% | Real (mostly electric) |
| 90211 | Anaheim Regional Transportation | 2023 | 177 | 1,051,411 | 0.17 | 69% | Real |
| 90211 | Anaheim Regional Transportation | 2024 | 254 | 1,092,042 | 0.23 | 69% | Real |
| 90211 | Anaheim Regional Transportation | 2025 | 113 | 1,051,336 | 0.11 | 72% | Real |
| 80107 | University of Montana (ASUM) | 2023 | 28 | 59,648 | 0.47 | 56% | Real (half electric) |
| 80107 | University of Montana (ASUM) | 2024 | 36 | 64,996 | 0.55 | 56% | Real |
| 50117 | Laketran | 2021 | 291 | 795,951 | 0.37 | 37% | Check (partly electric) |
| 50117 | Laketran | 2024 | 924 | 1,172,354 | 0.79 | 36% | Plausible |
| 50117 | Laketran | 2025 | 845 | 1,199,937 | 0.70 | 28% | Plausible |
| 90310 | Tulare County RTA | 2023 | 1,368 | 1,891,805 | 0.72 | 16% | Borderline |
| 90310 | Tulare County RTA | 2024 | 1,319 | 1,823,661 | 0.72 | 4% | Borderline |

The 0.8–8 kg window is a first guess. Small gasoline cutaway fleets can legitimately sit near 0.7–0.9 kg per mile, so
Phase 4.1 should combine it with a year-over-year jump rule and a fuel-type-aware range.

## Appendix B — Largest agencies with fewer than 7 years of bus fuel

| NTD ID | Agency | State | Years | First | Last | CO₂ in last year (t) | Likely reason |
|---|---|---|---|---|---|---|---|
| 90166 | LACMTA – Small Operators | CA | 1 | 2015 | 2015 | 12,445 | Reporting unit dropped |
| 90306 | Stanislaus Regional Transit Authority | CA | 4 | 2022 | 2025 | 7,727 | Merger (Modesto) |
| 30206 | rabbittransit (Susquehanna RTA) | PA | 3 | 2023 | 2025 | 6,382 | Merger (Capital Area Transit) |
| 00040 | Sound Transit | WA | 2 | 2024 | 2025 | 6,178 | Fuel previously reported by contractors |
| 60278 | Texas A&M University | TX | 1 | 2025 | 2025 | 4,631 | New Full Reporter |
| 30024 | Berks Area RTA | PA | 2 | 2015 | 2016 | 4,340 | Merged into SCTA |
| 30205 | RTA of Central Maryland | MD | 4 | 2022 | 2025 | 3,573 | Merger (Howard County) |
| 30018 | Red Rose Transit Authority | PA | 2 | 2015 | 2016 | 2,987 | Merged into SCTA |
| 91059 | Kern Regional Transit | CA | 1 | 2024 | 2024 | 2,890 | Fuel reported one year only |
| 20185 | Centro of Oneida | NY | 1 | 2015 | 2015 | 2,796 | Stopped reporting separately |
| 20082 | New York City DOT | NY | 2 | 2015 | 2016 | 2,568 | Stopped |
| 40102 | Coast RTA | SC | 3 | 2015 | 2025 | 2,145 | Gaps |
| 40179 | Broward County Community Bus Service | FL | 1 | 2015 | 2015 | 2,096 | Stopped |
| 60273 | University of Texas Rio Grande Valley | TX | 3 | 2023 | 2025 | 1,945 | New Full Reporter |
| 90310 | Tulare County RTA | CA | 4 | 2022 | 2025 | 1,894 | Merger (City of Tulare) |

"Likely reason" is inferred from the data (start and end years, same state). It is not yet confirmed.
