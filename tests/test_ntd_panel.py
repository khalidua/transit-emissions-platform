import numpy as np
import pandas as pd
import pytest

from src.ntd import panel
from src.ntd.io import MILES_FUELS, QTY_COLS


def _fuel_rows(rows):
    """rows: (ntd_id, year, mode, tos, {qty: value})"""
    out = []
    for nid, y, mode, tos, q in rows:
        r = {"ntd_id": nid, "report_year": y, "mode": mode, "tos": tos, "agency": f"A{nid}", "state": "MA",
             "reporter_type": "Full Reporter", "any_flag": False}
        r.update({c: np.nan for c in QTY_COLS + [f"miles_{f}" for f in MILES_FUELS]})
        r.update(q)
        out.append(r)
    return pd.DataFrame(out)


def test_bus_is_mb_plus_rb_both_services_and_commuter_bus_is_separate():
    fe = _fuel_rows([("1", 2020, "MB", "DO", {"diesel_gal": 1000.0}), ("1", 2020, "MB", "PT", {"diesel_gal": 500.0}),
                     ("1", 2020, "RB", "DO", {"cng_gal": 100.0}), ("1", 2020, "CB", "PT", {"diesel_gal": 9999.0})])
    bus = panel.fuel_agency_year(fe, panel.BUS)
    assert bus["diesel_gal"].item() == 1500 and bus["cng_gal"].item() == 100     # CB not mixed in
    cb = panel.fuel_agency_year(fe, panel.COMMUTER)
    assert cb["diesel_gal"].item() == 9999


def test_co2_factors_biodiesel_other_fuel_and_electric():
    fe = _fuel_rows([("1", 2020, "MB", "DO", {"diesel_gal": 1000.0, "biodiesel_gal": 100.0, "other_gal": 10.0,
                                              "cng_gal": 200.0, "elec_batt_kwh": 5e5})])
    g = panel.fuel_agency_year(fe, panel.BUS)
    expect = (1000 * 10.21 + 200 * 0.05444 * 123.57 + 100 * 9.45 + 10 * 10.21) / 1000    # electricity: zero tailpipe
    assert g["co2_t"].item() == pytest.approx(expect)
    assert g["co2_dge_t"].item() == pytest.approx(expect + 200 * 0.05444 * (139.0 - 123.57) / 1000)
    assert g["has_fuel"].item()


def test_fleet_features_weighted_by_active_buses_and_shared_records_count_once():
    rvi = pd.DataFrame([
        # rvi 1 is shared by MB and RB (repeated per mode in the inventory): must count once
        dict(ntd_id="1", report_year=2020, rvi_id=1, mode="MB", active_fleet=30, manufacture_year=2010, vehicle_length_ft=40, fuel_type="Diesel Fuel"),
        dict(ntd_id="1", report_year=2020, rvi_id=1, mode="RB", active_fleet=30, manufacture_year=2010, vehicle_length_ft=40, fuel_type="Diesel Fuel"),
        dict(ntd_id="1", report_year=2020, rvi_id=2, mode="MB", active_fleet=10, manufacture_year=2019, vehicle_length_ft=40, fuel_type="Hybrid Diesel"),
        dict(ntd_id="1", report_year=2020, rvi_id=3, mode="MB", active_fleet=10, manufacture_year=1870, vehicle_length_ft=932, fuel_type="Electric Battery"),
        dict(ntd_id="1", report_year=2020, rvi_id=4, mode="DR", active_fleet=99, manufacture_year=2020, vehicle_length_ft=20, fuel_type="Gasoline"),
    ])
    f = panel.fleet_agency_year(rvi).iloc[0]
    assert f["active_buses"] == 50                                   # 30 + 10 + 10; demand response excluded
    assert f["avg_age"] == pytest.approx((30 * 10 + 10 * 1) / 40)     # impossible year 1870 ignored
    assert f["avg_length_ft"] == 40                                   # impossible length 932 ft ignored
    assert f["share_hybrid"] == pytest.approx(0.2) and f["share_bev"] == pytest.approx(0.2)
    assert f["share_new"] == pytest.approx(0.2)                       # built 2019 or later


def _panel(rows):
    base = dict(agency="A", state="MA", has_fuel=True, elec_batt_kwh=0.0, active_buses=50.0, share_bev=0.0,
                share_hybrid=0.0, share_cng=0.0, any_flag=False, light_fuel_share=0.0)
    return pd.DataFrame([{**base, **r} for r in rows])


def test_cleaning_rules():
    rows = []
    for y, co2 in zip(range(2015, 2020), [2000, 2100, 10, 2050, 2000]):        # 2017: typo (0.005 kg/mile)
        rows.append(dict(ntd_id="1", report_year=y, co2_t=co2, vrm=1e6))
    for y, co2 in zip(range(2015, 2020), [2000, 2000, 4000, 2000, 2000]):      # 2017: isolated spike x2
        rows.append(dict(ntd_id="2", report_year=y, co2_t=co2, vrm=1e6))
    rows.append(dict(ntd_id="3", report_year=2015, co2_t=0.0, vrm=1e6, share_bev=1.0, elec_batt_kwh=1e6))  # electric
    rows.append(dict(ntd_id="4", report_year=2015, co2_t=2000, vrm=1e6, active_buses=5.0))                # small
    rows.append(dict(ntd_id="5", report_year=2015, co2_t=9000, vrm=1e6))                                  # 9 kg/mile
    p = panel.add_flags(_panel(rows)).set_index(["ntd_id", "report_year"])
    assert p.loc[("1", 2017), "f_intensity_low"] and not p.loc[("1", 2017), "usable"]
    assert p.loc[("1", 2016), "usable"] and p.loc[("1", 2018), "usable"]
    assert p.loc[("2", 2017), "f_intensity_spike"] and not p.loc[("2", 2016), "f_intensity_spike"]
    assert p.loc[("3", 2015), "usable"]                                         # zero tailpipe is real, not an error
    assert p.loc[("4", 2015), "f_small_lt10"] and not p.loc[("4", 2015), "usable"]
    assert p.loc[("5", 2015), "f_intensity_high"]
    assert p.loc[("1", 2017), "exclusion_reasons"] == "intensity_low,intensity_spike"   # too low AND an isolated drop


def test_series_segments_start_at_gaps_and_mergers_and_runs_respect_them():
    rows = [dict(ntd_id="30202", report_year=y, co2_t=2000, vrm=1e6) for y in (2017, 2018, 2019)]   # merger successor
    rows += [dict(ntd_id="9", report_year=y, co2_t=2000, vrm=1e6) for y in (2015, 2016, 2018, 2019, 2020)]  # gap 2017
    p = panel.add_flags(_panel(rows))
    nine = p[p.ntd_id == "9"].set_index("report_year")
    assert nine.loc[2018, "series_start"] and nine.loc[2018, "segment"] == 2
    assert p[(p.ntd_id == "30202") & (p.report_year == 2017)]["event"].item() == "merger_successor"
    runs = panel.usable_runs(p).set_index("ntd_id")
    assert runs.loc["9", "longest_usable_run"] == 3 and runs.loc["30202", "longest_usable_run"] == 3
