"""AI 3 step 2: gtfs2emis pilot. The rules are in pilot_spec.json, with one change in pilot_amendment.json.

    python -m src.ai3.pilot download          # archived timetables, one request at a time
    python -m src.ai3.pilot prepare 70014     # days per year for each trip, fleet table
    Rscript src/ai3/pilot_run.R 70014         # gtfs2emis
    python -m src.ai3.pilot report            # compare with reported fuel
"""
from __future__ import annotations

import datetime as dt
import io
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
SPEC = json.loads((Path(__file__).parent / "pilot_spec.json").read_text())
GTFS = ROOT / "data/raw/ai3_pilot/gtfs"
OUT = ROOT / "data/interim/ai3_step2"
INFO = ROOT / "data/raw/ntd_agency_info/agency_info_2025.csv"
RVI = ROOT / "data/interim/ntd/vehicle_inventory.parquet"
PANEL = ROOT / "data/interim/ai2_phase4_1/agency_year_panel.parquet"
BUS_MODES = ("MB", "RB", "CB")
OLDEST_MODEL_YEAR, NEWEST_MODEL_YEAR = 1992, 2020   # in the 2020 factors, for both diesel and CNG
EMPTY_RUN = 14   # pilot_amendment.json
KM_PER_MILE = 1.609344
DOW = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
SUNDAY = 6


def fiscal_year(end: dt.date) -> list[dt.date]:
    start = dt.date(end.year - 1, end.month, end.day) + dt.timedelta(1) if (end.month, end.day) != (2, 29) else dt.date(end.year - 1, 3, 1)
    return [start + dt.timedelta(i) for i in range((end - start).days + 1)]


def holidays(year: int) -> set[dt.date]:
    def nth(month: int, weekday: int, n: int) -> dt.date:
        first = dt.date(year, month, 1)
        return first + dt.timedelta((weekday - first.weekday()) % 7 + 7 * (n - 1))
    memorial = max(d for d in (dt.date(year, 5, 25) + dt.timedelta(i) for i in range(7)) if d.weekday() == 0)
    return {dt.date(year, 1, 1), memorial, dt.date(year, 7, 4), nth(9, 0, 1), nth(11, 3, 4), dt.date(year, 12, 25)}


def services_by_day(cal: pl.DataFrame, exc: pl.DataFrame) -> dict[dt.date, set[str]]:
    """Active service IDs on every date the timetable covers (first to last date in calendar and calendar_dates)."""
    day = lambda s: dt.datetime.strptime(s.strip(), "%Y%m%d").date()
    rows = [(r["service_id"], day(r["start_date"]), day(r["end_date"]), [r[d].strip() == "1" for d in DOW]) for r in cal.to_dicts()]
    ex = [(r["service_id"], day(r["date"]), r["exception_type"].strip()) for r in exc.to_dicts()]
    edges = [d for _, a, b, _ in rows for d in (a, b)] or [d for _, d, _ in ex]
    first, last = min(edges), max(edges)
    out = {}
    for i in range((last - first).days + 1):
        d = first + dt.timedelta(i)
        out[d] = {s for s, a, b, w in rows if a <= d <= b and w[d.weekday()]}
    for s, d, kind in ex:
        if d in out:
            (out[d].add if kind == "1" else out[d].discard)(s)
    return out


def only(active: dict[dt.date, set[str]], with_buses: set[str]) -> dict[dt.date, set[str]]:
    """Keep the services that have bus trips. Calendars can hold services without any (Mobile's Sunday)."""
    return {d: s & with_buses for d, s in active.items()}


def covered(active: dict[dt.date, set[str]]) -> dict[dt.date, set[str]]:
    """Drop dates the timetable does not really cover: before the first and after the last bus, and any run of
    EMPTY_RUN or more days without a bus. Agencies cancel every day after a timetable ends instead of closing it."""
    served = sorted(d for d, s in active.items() if s)
    keep = set(served)
    for a, b in zip(served, served[1:]):
        gap = [a + dt.timedelta(i) for i in range(1, (b - a).days)]
        if len(gap) < EMPTY_RUN:
            keep.update(gap)
    return {d: s for d, s in active.items() if d in keep}


def service_days(active: dict[dt.date, set[str]], year: list[dt.date]) -> dict[str, float]:
    """Days each service runs in the fiscal year. Days the timetable does not cover get the average of that weekday."""
    hol = set().union(*(holidays(y) for y in {d.year for d in list(active) + year}))
    active = covered(active)
    mean = []
    for w in range(7):
        days = [s for d, s in active.items() if d.weekday() == w and d not in hol]
        if not days:
            raise ValueError(f"the timetable has no ordinary {DOW[w]}")
        mean.append({s: sum(s in x for x in days) / len(days) for s in set().union(*days)})
    out: dict[str, float] = {}
    for d in year:
        today = dict.fromkeys(active[d], 1.0) if d in active else mean[SUNDAY if d in hol else d.weekday()]
        for s, n in today.items():
            out[s] = out.get(s, 0.0) + n
    return out


def read(z: zipfile.ZipFile, name: str, columns: tuple[str, ...]) -> pl.DataFrame:
    path = next((n for n in z.namelist() if n.split("/")[-1] == name), None)
    if path is None or not z.read(path).strip():
        return pl.DataFrame(schema={c: pl.String for c in columns})
    d = pl.read_csv(io.BytesIO(z.read(path)), infer_schema_length=0)
    d = d.rename({c: c.strip().lstrip("\ufeff") for c in d.columns})
    return d.with_columns(pl.lit(None, pl.String).alias(c) for c in columns if c not in d.columns).select(columns)


def is_bus(route_type: str) -> bool:
    t = int(route_type)
    return t == 3 or 700 <= t <= 716


def fleet(inventory: pl.DataFrame, weight: str = "active_fleet") -> pl.DataFrame:
    """Model-year shares in the form gtfs2emis expects."""
    f = (inventory.filter(pl.col("manufacture_year").is_not_null() & (pl.col(weight).fill_null(0) > 0))
         .with_columns(pl.col("manufacture_year").cast(pl.Int64).clip(OLDEST_MODEL_YEAR, NEWEST_MODEL_YEAR).alias("model_year"))
         .group_by("model_year").agg(pl.col(weight).sum().alias("n")).sort("model_year"))
    return f.with_columns((pl.col("n") / pl.col("n").sum()).alias("share"))


def download() -> None:
    GTFS.mkdir(parents=True, exist_ok=True)
    for n, a in SPEC["agencies"].items():
        path = GTFS / f"{n}_{a['capture']}.zip"
        if path.exists():
            print(n, "already here"); continue
        url = f"https://web.archive.org/web/{a['capture']}id_/{a['url']}"
        for wait in (3, 8, 0):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "gtfs-coverage-check/1.0"})
                with urllib.request.urlopen(req, timeout=40) as r:
                    b, final = r.read(), r.geturl()
                zipfile.ZipFile(io.BytesIO(b)).testzip()
                path.write_bytes(b)
                print(n, a["name"], len(b), "bytes, served as", final.split("/web/")[-1][:14], flush=True)
                break
            except Exception as e:
                print(n, a["name"], type(e).__name__, str(e)[:120], flush=True)
                time.sleep(wait)
        time.sleep(1)


def prepare(ntd: str, a: dict | None = None, gtfs: Path = GTFS, out: Path = OUT) -> dict:
    a = a or SPEC["agencies"][ntd]
    path = gtfs / f"{ntd}_{a['capture']}.zip"
    z = zipfile.ZipFile(path)
    cal = read(z, "calendar.txt", ("service_id", "start_date", "end_date", *DOW))
    exc = read(z, "calendar_dates.txt", ("service_id", "date", "exception_type"))
    routes = read(z, "routes.txt", ("route_id", "route_type"))
    trips = read(z, "trips.txt", ("trip_id", "route_id", "service_id", "shape_id", "block_id"))
    freq = read(z, "frequencies.txt", ("trip_id",))
    end = pl.read_csv(INFO, infer_schema_length=0).filter(pl.col("ntd_id").str.zfill(5) == ntd)["fy_end_date"][0][:10]
    year = fiscal_year(dt.date.fromisoformat(end))
    bus = trips.join(routes.filter(pl.col("route_type").map_elements(is_bus, return_dtype=pl.Boolean)), on="route_id")
    active = covered(only(services_by_day(cal, exc), set(bus["service_id"])))
    days = service_days(active, year)
    bus = bus.with_columns(pl.col("service_id").replace_strict(days, default=0.0, return_dtype=pl.Float64).alias("days")).filter(pl.col("days") > 0)
    d = out / ntd
    d.mkdir(parents=True, exist_ok=True)
    bus.select("trip_id", "route_id", "service_id", "shape_id", "days").write_csv(d / "trips.csv")
    inv = pl.read_parquet(RVI).filter((pl.col("ntd_id") == ntd) & (pl.col("report_year") == SPEC["report_year"]) & pl.col("mode").is_in(BUS_MODES))
    fleet(inv).write_csv(d / "fleet.csv")
    fleet(inv, "miles_period").write_csv(d / "fleet_by_miles.csv")
    info = {"ntd_id": ntd, "name": a["name"], "fuel": a["fuel"], "zip": str(path), "fiscal_year": [str(year[0]), str(year[-1])],
            "timetable_dates": [str(min(active)), str(max(active))],
            "fiscal_days_covered": sum(x in active for x in year), "fiscal_days": len(year),
            "bus_trips": bus.height, "trips_without_shape": bus.filter(pl.col("shape_id").is_null()).height,
            "all_route_types": dict(routes["route_type"].value_counts().iter_rows()), "frequency_trips": freq.height,
            "trips_per_year": bus["days"].sum()}
    (d / "prepare.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))
    return info


def report() -> pl.DataFrame:
    panel = pl.read_parquet(PANEL).filter(pl.col("report_year") == SPEC["report_year"])
    rows = []
    for n, a in SPEC["agencies"].items():
        path = OUT / n / "result.json"
        if not path.exists():
            continue
        r, p = json.loads(path.read_text()), panel.filter(pl.col("ntd_id") == n).to_dicts()[0]
        miles = r["km_year"] / KM_PER_MILE
        rows.append({"ntd_id": n, "name": a["name"], "minutes": r["seconds"] / 60, "reported_t": p["co2_t"], "gtfs2emis_t": r["co2_t"],
                     "gap": p["co2_t"] / r["co2_t"], "timetable_match": p["vrm"] / miles, "empty_driving": p["fuel_miles"] / p["vrm"],
                     "co2_per_mile": (p["co2_t"] / p["fuel_miles"]) / (r["co2_t"] / miles),
                     "hours_match": p["vrh"] / r["hours_year"], "gap_fleet_by_miles": p["co2_t"] / r["co2_t_fleet_by_miles"]})
    t = pl.DataFrame(rows)
    if t.height > 1:
        g = np.log(t["gap"].to_numpy())
        fixed = np.exp((g.sum() - g) / (len(g) - 1))   # mean gap of the other agencies
        t = t.with_columns(pl.Series("error_alone_pct", 100 * (1 / np.exp(g) - 1)), pl.Series("error_after_fixed_pct", 100 * (fixed / np.exp(g) - 1)))
    t.write_csv(OUT / "pilot_results.csv")
    with pl.Config(tbl_cols=30, tbl_width_chars=260, tbl_formatting="ASCII_MARKDOWN", float_precision=3):
        print(t)
    if t.height > 1:
        print("mean abs error, gtfs2emis alone: %.1f%%, after one fixed correction: %.1f%%" % (t["error_alone_pct"].abs().mean(), t["error_after_fixed_pct"].abs().mean()))
    return t


if __name__ == "__main__":
    {"download": download, "prepare": prepare, "report": report}[sys.argv[1]](*sys.argv[2:])
