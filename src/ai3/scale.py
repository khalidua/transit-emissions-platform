"""AI 3 step 3: gtfs2emis against reported fuel for about 50 agencies. The rules are in scale_spec.json.

    python -m src.ai3.scale select      # which agencies qualify
    python -m src.ai3.scale download    # archived timetables, one at a time; run again to continue
    python -m src.ai3.scale climate     # degree days in each fiscal year
    python -m src.ai3.scale run         # prepare + gtfs2emis; run again to continue
    python -m src.ai3.scale report
"""
from __future__ import annotations

import datetime as dt
import io
import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from src.ai3 import pilot as p

ROOT = p.ROOT
OUT = ROOT / "data/interim/ai3_step3"
GTFS = ROOT / "data/raw/ai3_scale/gtfs"
STEP1 = ROOT / "data/interim/ai3_step1"
YEAR = 2025
MIN_DAYS, MAX_LOST, MATCH = 28, 0.02, 0.15
BASE_C = 18.0
FEATURES = ["cng", "kmh", "avg_age", "avg_length_ft", "log_buses", "hdd", "cdd"]


def fiscal_years() -> dict[str, list[dt.date]]:
    t = pl.read_csv(p.INFO, infer_schema_length=0).filter(pl.col("fy_end_date").is_not_null()).unique("ntd_id")
    return {n.zfill(5): p.fiscal_year(dt.date.fromisoformat(e[:10])) for n, e in t.select("ntd_id", "fy_end_date").iter_rows()}


def closest(captures: list[str], year: list[dt.date]) -> str | None:
    """The capture inside the fiscal year that is closest to its middle."""
    day = lambda c: dt.datetime.strptime(c[:8], "%Y%m%d").date()
    inside = [c for c in captures if year[0] <= day(c) <= year[-1]]
    return min(inside, key=lambda c: (abs((day(c) - year[len(year) // 2]).days), c)) if inside else None


def select() -> None:
    years = fiscal_years()
    caps = {r["key"]: r["captures"] for r in map(json.loads, (STEP1 / "wayback.jsonl").read_text().splitlines())}
    links = pl.read_csv(STEP1 / "agency_links.csv", infer_schema_length=0)
    owners = dict(links.group_by("key").agg(pl.col("ntd_id").n_unique()).iter_rows())
    found: dict[str, list] = {}
    for n, k, u in links.unique(["ntd_id", "key"], keep="first", maintain_order=True).select("ntd_id", "key", "url").iter_rows():
        c = closest(caps.get(k, []), years[n]) if n in years else None
        if c:
            found.setdefault(n, []).append((k, u, c))
    panel = pl.read_parquet(p.PANEL).filter((pl.col("report_year") == YEAR) & pl.col("usable"))
    liquid = pl.sum_horizontal("diesel_gal", "biodiesel_gal", "other_gal")
    total = liquid + pl.sum_horizontal("gasoline_gal", "lpg_gal", "cng_gal")
    panel = panel.with_columns(d=liquid / total, c=pl.col("cng_gal") / total)
    out = {}
    for r in panel.sort("ntd_id").to_dicts():
        f = found.get(r["ntd_id"], [])
        fuel = "D" if r["d"] >= .95 else "CNG" if r["c"] >= .95 else None
        if len(f) == 1 and owners[f[0][0]] == 1 and fuel and r["share_hybrid"] <= .05 and r["share_bev"] <= .05:
            out[r["ntd_id"]] = {"name": r["agency"], "state": r["state"], "fuel": fuel, "capture": f[0][2], "url": f[0][1]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "agencies.json").write_text(json.dumps(out, indent=1))
    print(len(out), "agencies:", sum(a["fuel"] == "D" for a in out.values()), "diesel,", sum(a["fuel"] == "CNG" for a in out.values()), "CNG")


def agencies() -> dict[str, dict]:
    return json.loads((OUT / "agencies.json").read_text())


def download(budget: str = "3000") -> None:
    GTFS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    todo = [(n, a) for n, a in agencies().items() if not (GTFS / f"{n}_{a['capture']}.zip").exists()]
    print(len(todo), "to download", flush=True)
    for attempt in range(3):
        failed = []
        for n, a in todo:
            if time.time() - t0 > float(budget):
                print("time is up"); return
            old = p.GTFS / f"{n}_{a['capture']}.zip"
            path = GTFS / f"{n}_{a['capture']}.zip"
            try:
                if old.exists():
                    b = old.read_bytes()
                else:
                    req = urllib.request.Request(f"https://web.archive.org/web/{a['capture']}id_/{a['url']}", headers={"User-Agent": "gtfs-coverage-check/1.0"})
                    with urllib.request.urlopen(req, timeout=60) as r:
                        b = r.read()
                    time.sleep(1)
                if zipfile.ZipFile(io.BytesIO(b)).testzip():
                    raise ValueError("damaged zip")
                path.write_bytes(b)
                print(f"{n} {a['name'][:40]} {len(b) / 1e6:.1f} MB", flush=True)
            except Exception as e:
                failed.append((n, a))
                print(f"{n} {a['name'][:40]} FAILED {type(e).__name__} {str(e)[:90]}", flush=True)
                time.sleep(4)
        todo = failed
        if not todo:
            break
    (OUT / "download_failed.json").write_text(json.dumps([n for n, _ in todo]))
    print("done, failed:", [n for n, _ in todo])


def climate() -> None:
    """Degree days from daily mean temperature (Open-Meteo archive, ERA5) at the middle of the agency's stops."""
    path = OUT / "climate.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    years = fiscal_years()
    for n, a in agencies().items():
        f = GTFS / f"{n}_{a['capture']}.zip"
        if n in done or not f.exists():
            continue
        s = p.read(zipfile.ZipFile(f), "stops.txt", ("stop_lat", "stop_lon")).select(pl.all().str.strip_chars().cast(pl.Float64, strict=False)).drop_nulls()
        s = s.filter((pl.col("stop_lat") != 0) & (pl.col("stop_lon") != 0))
        q = {"latitude": round(s["stop_lat"].median(), 2), "longitude": round(s["stop_lon"].median(), 2), "start_date": str(years[n][0]),
             "end_date": str(years[n][-1]), "daily": "temperature_2m_mean", "timezone": "auto"}
        try:
            with urllib.request.urlopen("https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(q), timeout=30) as r:
                t = np.array(json.loads(r.read())["daily"]["temperature_2m_mean"], float)
        except Exception as e:
            print(n, type(e).__name__, e); time.sleep(2); continue
        done[n] = {"days": int(np.isfinite(t).sum()), "hdd": float(np.nansum(np.clip(BASE_C - t, 0, None))), "cdd": float(np.nansum(np.clip(t - BASE_C, 0, None)))}
        path.write_text(json.dumps(done, indent=1))
        time.sleep(.3)
    print(len(done), "agencies with climate")


def one(n: str, a: dict) -> tuple[str, str]:
    """'ok', or the reason the agency is left out."""
    d = OUT / n
    if (d / "result.json").exists():
        return n, "ok"
    if not (GTFS / f"{n}_{a['capture']}.zip").exists():
        return n, "file: no download"
    try:
        i = p.prepare(n, a, GTFS, OUT)
    except ValueError as e:
        return n, f"dates: {e}"
    except Exception as e:
        return n, f"file: {type(e).__name__} {str(e)[:120]}"
    if i["frequency_trips"]:
        return n, "frequencies"
    if i["fiscal_days_covered"] < MIN_DAYS:
        return n, f"dates: {i['fiscal_days_covered']} days covered"
    if not i["bus_trips"]:
        return n, "file: no bus trips"
    if i["trips_without_shape"] > MAX_LOST * i["bus_trips"]:
        return n, f"shapes: {i['trips_without_shape']} of {i['bus_trips']} trips without a shape"
    with open(d / "run.log", "w") as log:
        try:
            r = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=3G", "-p", "MemorySwapMax=0", "Rscript", "src/ai3/pilot_run.R", n, str(OUT)],
                               cwd=ROOT, stdout=log, stderr=log, timeout=3600)
        except subprocess.TimeoutExpired:
            return n, "time: over 60 minutes"
    return n, "ok" if r.returncode == 0 else f"gtfs2emis stopped (exit {r.returncode}), see run.log"


def run(workers: str = "2") -> None:
    status, t0 = {}, time.time()
    todo = sorted(agencies().items(), key=lambda x: (GTFS / f"{x[0]}_{x[1]['capture']}.zip").stat().st_size if (GTFS / f"{x[0]}_{x[1]['capture']}.zip").exists() else 0)
    with ThreadPoolExecutor(int(workers)) as ex:
        for n, s in ex.map(lambda x: one(*x), todo):
            status[n] = s
            (OUT / "status.json").write_text(json.dumps(status, indent=1))
            print(f"## {len(status)}/{len(todo)} {n} {s} {time.time() - t0:.0f}s", flush=True)


def ridge(x: np.ndarray, y: np.ndarray, new: np.ndarray, penalty: float = 1.0) -> float:
    m, s = x.mean(0), x.std(0)
    s[s == 0] = 1
    z = (x - m) / s
    b = np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return float(y.mean() + ((new - m) / s) @ b)


def corrections(t: pl.DataFrame) -> pl.DataFrame:
    """Absolute error (%) of each method, each agency scored with a correction learned from the others."""
    y, fuel, x = np.log(t["gap"].to_numpy()), t["fuel"].to_numpy(), t.select(FEATURES).to_numpy().astype(float)
    n = len(y)
    pred = {k: np.zeros(n) for k in ("A_alone", "B_one_number", "C_per_fuel", "D_signal")}
    for i in range(n):
        o = np.arange(n) != i
        pred["B_one_number"][i] = y[o].mean()
        pred["C_per_fuel"][i] = y[o & (fuel == fuel[i])].mean()
        pred["D_signal"][i] = ridge(x[o], y[o], x[i])
    return t.with_columns(pl.Series(k, 100 * np.abs(np.exp(v - y) - 1)) for k, v in pred.items())


def compare(t: pl.DataFrame, a: str, b: str, rounds: int = 5000) -> tuple[float, float, float]:
    """Change in mean error of a against b in %, with a 95% bootstrap interval over agencies."""
    x, y = t[a].to_numpy(), t[b].to_numpy()
    k = np.random.default_rng(0).integers(0, len(x), (rounds, len(x)))
    r = 100 * (x[k].mean(1) / y[k].mean(1) - 1)
    return 100 * (x.mean() / y.mean() - 1), *np.percentile(r, [2.5, 97.5])


def report() -> None:
    panel = pl.read_parquet(p.PANEL)
    now = {r["ntd_id"]: r for r in panel.filter(pl.col("report_year") == YEAR).to_dicts()}
    clim, status, rows, left = json.loads((OUT / "climate.json").read_text()), json.loads((OUT / "status.json").read_text()), [], []
    for n, a in agencies().items():
        if status.get(n) != "ok":
            left.append((n, a["name"], status.get(n, "not run"))); continue
        r, q = json.loads((OUT / n / "result.json").read_text()), now[n]
        if r["trips_missing_share_of_year"] > MAX_LOST:
            left.append((n, a["name"], "shapes: %.0f%% of trips lost" % (100 * r["trips_missing_share_of_year"]))); continue
        miles = r["km_year"] / p.KM_PER_MILE
        rows.append({"ntd_id": n, "name": a["name"], "state": a["state"], "fuel": a["fuel"], "reported_t": q["co2_t"], "gtfs2emis_t": r["co2_t"], "gap": q["co2_t"] / r["co2_t"],
                     "timetable_match": q["vrm"] / miles, "empty_driving": q["fuel_miles"] / q["vrm"], "co2_per_mile": q["co2_t"] / q["fuel_miles"] / (r["co2_t"] / miles),
                     "minutes": r["seconds"] / 60, "cng": float(a["fuel"] == "CNG"), "kmh": r["km_year"] / r["hours_year"], "avg_age": q["avg_age"], "avg_length_ft": q["avg_length_ft"],
                     "buses": q["active_buses"], "log_buses": float(np.log(q["active_buses"])), "hdd": clim[n]["hdd"], "cdd": clim[n]["cdd"]})
    t = pl.DataFrame(rows)
    t = t.with_columns(main=(pl.col("timetable_match") - 1).abs() <= MATCH)
    print("left out:", *left, sep="\n  ")
    for label, s in (("MAIN SET", t.filter(pl.col("main"))), ("ALL THAT RAN", t)):
        s = corrections(s)
        s.write_csv(OUT / f"results_{'main' if label == 'MAIN SET' else 'all'}.csv")
        print(f"\n{label}: {s.height} agencies, {(s['fuel'] == 'D').sum()} diesel, {(s['fuel'] == 'CNG').sum()} CNG")
        for f in ("D", "CNG"):
            g = s.filter(pl.col("fuel") == f)["gap"]
            print(f"  gap {f}: geometric mean {np.exp(g.log().mean()):.3f}, middle 80% {g.quantile(.1):.2f}-{g.quantile(.9):.2f}")
        for m in ("A_alone", "B_one_number", "C_per_fuel", "D_signal"):
            print(f"  {m:13} mean error {s[m].mean():5.1f}%  median {s[m].median():5.1f}%  diesel {s.filter(pl.col('fuel') == 'D')[m].mean():5.1f}%  CNG {s.filter(pl.col('fuel') == 'CNG')[m].mean():5.1f}%")
        print("  C vs A: %+.1f%% [%+.1f, %+.1f]" % compare(s, "C_per_fuel", "A_alone"))
        print("  D vs C: %+.1f%% [%+.1f, %+.1f]" % compare(s, "D_signal", "C_per_fuel"))
    h = panel.filter(pl.col("ntd_id").is_in(t["ntd_id"].to_list()) & (pl.col("report_year") >= 2022) & pl.col("usable")).sort("ntd_id", "report_year")
    h = h.with_columns(i=pl.col("co2_t") / pl.col("fuel_miles")).with_columns(ch=(pl.col("i") / pl.col("i").shift(1).over("ntd_id") - 1).abs() * 100)["ch"].drop_nulls()
    print(f"\nreported CO2 per mile changes from one year to the next: mean {h.mean():.1f}%, median {h.median():.1f}%")


if __name__ == "__main__":
    {"select": select, "download": download, "climate": climate, "run": run, "report": report}[sys.argv[1]](*sys.argv[2:])
