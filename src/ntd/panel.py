"""AI 2 Phase 4.1: the agency-year panel (one row per bus agency per report year, 2015–2025).

    python -m src.ntd.panel        # needs data/interim/ntd/*.parquet (python -m src.ntd.io)

Writes data/interim/ai2_phase4_1/:
    agency_year_panel.parquet   the panel, every row kept, with cleaning flags and a `usable` column
    cleaning_log.csv            agency-years caught by each rule
    flagged_rows.csv            every flagged agency-year with its reasons
    national_totals.csv         yearly national totals (cross-check with the Phase 4.0 report)
    mbta.csv                    MBTA (NTD ID 10003) worked example

Definitions (implementation plan, Phase 4.1; decisions in docs/A2_phase4_0.md, section 8):
- Bus = modes MB + RB, directly operated and purchased transportation combined. Commuter bus (CB) is kept in
  separate columns (cb_*) and never mixed into the target.
- Target: tailpipe CO2 (t) = sum of fuel x EPA factor, including biodiesel and "other fuel" (renewable diesel).
  Electricity and hydrogen count as zero tailpipe. CNG is in gasoline gallon equivalents (GGE) by default;
  co2_dge_t gives the diesel-gallon-equivalent alternative (the unit is not stated by NTD).
- Miles: TS2.1 vehicle revenue miles (VRM). Intensity = kg CO2 per revenue mile.
- Fleet: Revenue Vehicle Inventory, MB + RB, weighted by active vehicles.
Flagged rows stay in the panel with their reasons and are excluded from modelling (`usable` = False); nothing is
silently repaired.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.ntd.io import INTERIM as NTD_INTERIM, QTY_COLS, MILES_FUELS, ROOT, sha256

OUT = ROOT / "data" / "interim" / "ai2_phase4_1"
BUS, COMMUTER = ["MB", "RB"], ["CB"]
YEARS = range(2015, 2026)

# EPA, Emission Factors for Greenhouse Gas Inventories (April 2022); kg CO2 per unit
EF = {"diesel_gal": 10.21, "gasoline_gal": 8.78, "lpg_gal": 5.68, "cng_gal": 0.05444 * 123.57,   # CNG: per GGE
      "biodiesel_gal": 9.45, "other_gal": 10.21}                                                  # other = renewable diesel
CNG_SCF_GGE, CNG_SCF_DGE = 123.57, 139.0
FOSSIL = ["diesel_gal", "gasoline_gal", "lpg_gal", "cng_gal"]
ENERGY_COLS = ["diesel_gal", "gasoline_gal", "lpg_gal", "cng_gal", "biodiesel_gal", "other_gal", "hydrogen_kg",
               "elec_batt_kwh", "elec_prop_kwh"]

# cleaning thresholds
MIN_BUSES = 10
INTENSITY_MAX = 8.0          # kg CO2 per revenue mile; a diesel bus is normally 2–3.5
INTENSITY_MIN = 0.5          # typos sit far below (0.003-0.32); small-vehicle fleets steadily reach 0.7-1.0
SPIKE_FACTOR = 1.6           # an isolated year whose intensity differs from BOTH neighbours by more than x1.6
FLEET_JUMP = 0.30            # change of hybrid / CNG / BEV share by more than 30 points in one year (warning only)
COVID = (2020, 2021)

# Series breaks found in Phase 4.0 (docs/A2_phase4_0.md, section 5.5). Matched from the data (same state, one agency
# stops the year before another starts); not confirmed externally, so they are marked as breaks, not summed.
SERIES_EVENTS = [
    ("30202", 2017, "merger_successor", "South Central Transit Authority (PA); Red Rose 30018 + Berks Area RTA 30024"),
    ("30018", 2016, "merger_predecessor", "Red Rose Transit Authority, last year before SCTA"),
    ("30024", 2016, "merger_predecessor", "Berks Area RTA, last year before SCTA"),
    ("30206", 2023, "merger_successor", "rabbittransit (Susquehanna RTA); Capital Area Transit 30014 + CPTA 30027"),
    ("30014", 2022, "merger_predecessor", "Capital Area Transit, last year before rabbittransit"),
    ("30027", 2022, "merger_predecessor", "Central Pennsylvania TA, last year before rabbittransit"),
    ("90306", 2022, "merger_successor", "Stanislaus Regional Transit Authority; Modesto Area Express 90007"),
    ("90007", 2021, "merger_predecessor", "Modesto Area Express, last year before StanRTA"),
    ("30205", 2022, "merger_successor", "RTA of Central Maryland; County of Howard 30048"),
    ("30048", 2021, "merger_predecessor", "County of Howard, last year before RTA of Central Maryland"),
    ("90310", 2022, "merger_successor", "Tulare County RTA; City of Tulare 90244"),
    ("90244", 2021, "merger_predecessor", "City of Tulare (TIME), last year before Tulare County RTA"),
    ("00040", 2024, "reporting_change", "Sound Transit: bus fuel reported by contractors before 2024"),
    ("91059", 2024, "reporting_change", "Kern Regional Transit: fuel reported in 2024 only"),
]


# ---------------------------------------------------------------- building blocks
def fuel_agency_year(fe: pd.DataFrame, modes: list[str]) -> pd.DataFrame:
    """Fuel quantities summed over the given modes and both types of service, per agency x year, with CO2."""
    miles = [f"miles_{f}" for f in MILES_FUELS]
    d = fe[fe["mode"].isin(modes)].copy()
    d[QTY_COLS + miles] = d[QTY_COLS + miles].fillna(0)          # NTD writes zeros as blanks in the 2022+ CSVs
    g = d.groupby(["ntd_id", "report_year"]).agg(
        agency=("agency", "last"), state=("state", "last"), reporter_type=("reporter_type", "last"),
        modes=("mode", lambda s: "+".join(sorted(set(s)))), any_flag=("any_flag", "max"),
        **{c: (c, "sum") for c in QTY_COLS + miles}).reset_index()
    g["co2_fossil_t"] = sum(g[c] * EF[c] for c in FOSSIL) / 1000
    g["co2_bio_t"] = g["biodiesel_gal"] * EF["biodiesel_gal"] / 1000
    g["co2_other_t"] = g["other_gal"] * EF["other_gal"] / 1000
    g["co2_t"] = g["co2_fossil_t"] + g["co2_bio_t"] + g["co2_other_t"]
    g["co2_dge_t"] = g["co2_t"] + g["cng_gal"] * 0.05444 * (CNG_SCF_DGE - CNG_SCF_GGE) / 1000
    g["fuel_miles"] = g[miles].sum(axis=1)
    g["has_fuel"] = (g[ENERGY_COLS] > 0).any(axis=1)
    light = (g["gasoline_gal"] * EF["gasoline_gal"] + g["lpg_gal"] * EF["lpg_gal"]) / 1000
    g["light_fuel_share"] = np.where(g["co2_t"] > 0, light / g["co2_t"].where(g["co2_t"] > 0), 0.0)
    return g


def service_agency_year(sv: pd.DataFrame, modes: list[str]) -> pd.DataFrame:
    s = sv[sv["mode"].isin(modes)].groupby(["ntd_id", "year"])[["vrm", "vrh", "voms", "upt"]].sum(min_count=1)
    return s.reset_index().rename(columns={"year": "report_year"})


def fleet_agency_year(rvi: pd.DataFrame) -> pd.DataFrame:
    """Active-vehicle-weighted fleet features for MB + RB. A record shared by several modes counts once."""
    r = rvi[rvi["mode"].isin(BUS)].drop_duplicates(["report_year", "ntd_id", "rvi_id"]).copy()
    r["active_fleet"] = r["active_fleet"].fillna(0)
    myr = r["manufacture_year"].where(r["manufacture_year"].between(1950, r["report_year"] + 1))
    r["age"] = r["report_year"] - myr
    r["new"] = myr >= r["report_year"] - 1                                 # bought in the last year
    ln = r["vehicle_length_ft"].where(r["vehicle_length_ft"].between(15, 70))
    ft = r["fuel_type"].fillna("")
    kinds = {"hybrid": ft.str.contains("Hybrid"), "cng": ft.str.contains("Natural Gas") & ~ft.str.contains("Hybrid"),
             "bev": ft.eq("Electric Battery"),
             "diesel": ft.str.startswith("Diesel") & ~ft.str.contains("Hybrid|Electric"),
             "gasoline": ft.str.startswith("Gasoline") & ~ft.str.contains("Hybrid")}
    w = r["active_fleet"]
    cols = {"w": w, "w_age": w.where(r["age"].notna(), 0) * r["age"].fillna(0), "w_age_n": w.where(r["age"].notna(), 0),
            "w_len": w.where(ln.notna(), 0) * ln.fillna(0), "w_len_n": w.where(ln.notna(), 0),
            "w_new": w * r["new"], "w_myr_missing": w * myr.isna()}
    cols.update({f"w_{k}": w * m for k, m in kinds.items()})
    a = pd.DataFrame({"ntd_id": r["ntd_id"], "report_year": r["report_year"], **cols}).groupby(["ntd_id", "report_year"]).sum()
    out = pd.DataFrame(index=a.index)
    out["active_buses"] = a["w"]
    out["avg_age"] = a["w_age"] / a["w_age_n"].replace(0, np.nan)
    out["avg_length_ft"] = a["w_len"] / a["w_len_n"].replace(0, np.nan)
    for k in ["new", "myr_missing", *kinds]:
        out[f"share_{k}"] = a[f"w_{k}"] / a["w"].replace(0, np.nan)
    return out.reset_index()


# ---------------------------------------------------------------- cleaning
def _neighbour(p: pd.DataFrame, col: str, step: int) -> pd.Series:
    """Value of `col` in the agency's year - step (step=1) or year + 1 (step=-1); NaN if that year is absent."""
    k = p[["ntd_id", "report_year", col]].copy()
    k["report_year"] = k["report_year"] + step
    return p[["ntd_id", "report_year"]].merge(k, on=["ntd_id", "report_year"], how="left")[col].to_numpy()


def add_flags(p: pd.DataFrame) -> pd.DataFrame:
    p = p.sort_values(["ntd_id", "report_year"]).reset_index(drop=True)
    p["intensity_kg_vrm"] = p["co2_t"] * 1000 / p["vrm"].where(p["vrm"] > 0)
    p["electric_fleet"] = (p["share_bev"].fillna(0) >= 0.2) | (p["elec_batt_kwh"] > 0)
    p["f_no_service"] = ~(p["vrm"] > 0)
    p["f_no_fleet"] = ~(p["active_buses"] > 0)
    p["f_small_lt10"] = p["active_buses"].fillna(0) < MIN_BUSES
    it = p["intensity_kg_vrm"]
    p["f_intensity_high"] = it > INTENSITY_MAX
    p["f_intensity_low"] = (it < INTENSITY_MIN) & ~p["electric_fleet"]               # electric fleets legitimately emit ~0
    prev, nxt = _neighbour(p, "intensity_kg_vrm", 1), _neighbour(p, "intensity_kg_vrm", -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        up = (it / prev > SPIKE_FACTOR) & (it / nxt > SPIKE_FACTOR)
        down = (prev / it > SPIKE_FACTOR) & (nxt / it > SPIKE_FACTOR)
    p["f_intensity_spike"] = (up | down) & ~p["electric_fleet"]
    for k in ("hybrid", "cng", "bev"):
        d = np.abs(p[f"share_{k}"].to_numpy() - _neighbour(p, f"share_{k}", 1))
        p[f"w_fleet_jump_{k}"] = d > FLEET_JUMP
    p["w_fleet_mix_jump"] = p[[f"w_fleet_jump_{k}" for k in ("hybrid", "cng", "bev")]].any(axis=1)
    p = p.drop(columns=[f"w_fleet_jump_{k}" for k in ("hybrid", "cng", "bev")])
    p["covid"] = p["report_year"].isin(COVID)
    ev = pd.DataFrame(SERIES_EVENTS, columns=["ntd_id", "report_year", "event", "event_note"])
    p = p.merge(ev, on=["ntd_id", "report_year"], how="left")
    # a new series segment starts at a gap, at a merger successor's first year and at a reporting change
    gap = p.groupby("ntd_id")["report_year"].diff().ne(1)
    p["series_start"] = gap | p["event"].isin(["merger_successor", "reporting_change"])
    p["segment"] = p.groupby("ntd_id")["series_start"].cumsum().astype(int)
    p["w_questionable"] = p["any_flag"].fillna(False).astype(bool)
    hard = ["f_no_service", "f_no_fleet", "f_small_lt10", "f_intensity_high", "f_intensity_low", "f_intensity_spike"]
    p["usable"] = p["has_fuel"] & ~p[hard].any(axis=1)
    p["exclusion_reasons"] = p.apply(lambda r: ",".join(c[2:] for c in hard if r[c]), axis=1)
    return p


def usable_runs(p: pd.DataFrame) -> pd.DataFrame:
    """Per agency: longest run of consecutive usable years within one series segment."""
    u = p[p["usable"]].sort_values(["ntd_id", "report_year"])
    brk = (u.groupby("ntd_id")["report_year"].diff().ne(1)) | u["series_start"]
    u = u.assign(run=brk.groupby(u["ntd_id"]).cumsum())
    runs = u.groupby(["ntd_id", "run"]).agg(first=("report_year", "min"), last=("report_year", "max"), n=("report_year", "size"))
    best = runs.sort_values("n", ascending=False).groupby("ntd_id").head(1).reset_index()
    return best[["ntd_id", "first", "last", "n"]].rename(columns={"n": "longest_usable_run"})


# ---------------------------------------------------------------- build
def build(verbose: bool = True) -> pd.DataFrame:
    fe = pd.read_parquet(NTD_INTERIM / "fuel_energy.parquet")
    rvi = pd.read_parquet(NTD_INTERIM / "vehicle_inventory.parquet")
    sv = pd.read_parquet(NTD_INTERIM / "service.parquet")
    bus = fuel_agency_year(fe, BUS)
    bus = bus[bus["has_fuel"]]
    cb = fuel_agency_year(fe, COMMUTER)
    cb = cb[cb["has_fuel"]][["ntd_id", "report_year", "co2_t", "fuel_miles"]].rename(
        columns={"co2_t": "cb_co2_t", "fuel_miles": "cb_fuel_miles"})
    cb_svc = service_agency_year(sv, COMMUTER)[["ntd_id", "report_year", "vrm"]].rename(columns={"vrm": "cb_vrm"})
    p = (bus.merge(service_agency_year(sv, BUS), on=["ntd_id", "report_year"], how="left")
            .merge(fleet_agency_year(rvi), on=["ntd_id", "report_year"], how="left")
            .merge(cb, on=["ntd_id", "report_year"], how="left")
            .merge(cb_svc, on=["ntd_id", "report_year"], how="left"))
    p = add_flags(p)
    p = p.merge(usable_runs(p), on="ntd_id", how="left")
    p["longest_usable_run"] = p["longest_usable_run"].fillna(0).astype(int)

    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"source_files": {f.name: sha256(f) for f in sorted(NTD_INTERIM.glob("*.parquet"))},
            "co2_factors_kg": EF, "cng_unit": "GGE (co2_dge_t = DGE alternative)",
            "thresholds": {"min_buses": MIN_BUSES, "intensity_max": INTENSITY_MAX, "intensity_min": INTENSITY_MIN,
                           "spike_factor": SPIKE_FACTOR}}
    import pyarrow as pa, pyarrow.parquet as pq
    t = pa.Table.from_pandas(p, preserve_index=False)
    pq.write_table(t.replace_schema_metadata({**(t.schema.metadata or {}), b"provenance": json.dumps(meta).encode()}),
                   OUT / "agency_year_panel.parquet")

    rules = ["f_no_service", "f_no_fleet", "f_small_lt10", "f_intensity_high", "f_intensity_low", "f_intensity_spike",
             "w_fleet_mix_jump", "w_questionable", "covid"]
    log = pd.DataFrame([{"rule": r[2:] if r.startswith(("f_", "w_")) else r,
                         "kind": "exclude" if r.startswith("f_") else ("warning" if r.startswith("w_") else "flag"),
                         "agency_years": int(p[r].sum()), "co2_share": round(p.loc[p[r], "co2_t"].sum() / p["co2_t"].sum(), 4)}
                        for r in rules])
    log.loc[len(log)] = {"rule": "usable", "kind": "result", "agency_years": int(p["usable"].sum()),
                         "co2_share": round(p.loc[p["usable"], "co2_t"].sum() / p["co2_t"].sum(), 4)}
    log.to_csv(OUT / "cleaning_log.csv", index=False)
    p[p["exclusion_reasons"].ne("")][["ntd_id", "agency", "state", "report_year", "co2_t", "vrm", "intensity_kg_vrm", "active_buses",
                          "share_bev", "light_fuel_share", "exclusion_reasons"]].to_csv(OUT / "flagged_rows.csv", index=False)
    nat = p.groupby("report_year").agg(agencies=("ntd_id", "nunique"), co2_Mt=("co2_t", lambda s: s.sum() / 1e6),
                                       co2_usable_Mt=("co2_t", lambda s: s[p.loc[s.index, "usable"]].sum() / 1e6),
                                       vrm_M=("vrm", lambda s: s.sum() / 1e6), usable=("usable", "sum"))
    nat.round(3).to_csv(OUT / "national_totals.csv")
    p[p["ntd_id"] == "10003"].to_csv(OUT / "mbta.csv", index=False)
    if verbose:
        print(log.to_string(index=False))
        print(nat.round(2).to_string())
        print(f"panel: {len(p):,} agency-years, {p['ntd_id'].nunique()} agencies; usable {int(p['usable'].sum()):,} "
              f"from {p.loc[p['usable'], 'ntd_id'].nunique()} agencies -> {OUT.relative_to(ROOT)}")
    return p


if __name__ == "__main__":
    build()
