"""Go/no-go test for AI 2 replacement idea 3 (riders per route). Pass mark: src/ai2/passenger_gate_spec.json.

    python -m src.ai2.passenger_gate build [city ...]   # one row per route: riders, timetable service, people and jobs nearby
    python -m src.ai2.passenger_gate test               # train on five cities, test on the sixth

Design (fixed before any score was seen):
* Inputs for the formula AND the model: hours, trips, speed, route length, and people, jobs and no-car households within
  400 m of the route's stops. All as logs relative to the city's own average, because the city's total is known.
* Both predict riders per service hour, relative to the city. Prediction = hours x that, scaled to the city's total.
* The formula and the model settings are each chosen by leaving out one training city at a time.
"""
from __future__ import annotations

import calendar
import datetime as dt
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/passenger_gate"
OUT = ROOT / "data/interim/ai2_replacement"
SPEC = Path(__file__).with_name("passenger_gate_spec.json")
SPEC_SHA = "484cf8caf7779251881397f5b1dfdb5aeefd0b62cfe1ec62019dcb3e34b5edf6"

CITIES = {   # name: (timetables, month, states for Census blocks)
    "Boston": ([ROOT / "data/raw/gtfs_archive/20241021.zip"], (2024, 10), ["ma"]),
    "New York": ([RAW / f"gtfs/ny_{x}.zip" for x in ("b", "bx", "m", "q", "si", "busco")], (2026, 11), ["ny"]),
    "Chicago": ([RAW / "gtfs/chicago.zip"], (2025, 4), ["il"]),
    "Pittsburgh": ([RAW / "gtfs/pittsburgh.zip"], (2025, 4), ["pa"]),
    "Everett WA": ([RAW / "gtfs/everett.zip"], (2024, 4), ["wa"]),
    "Central Maryland": ([RAW / "gtfs/central_md.zip"], (2025, 4), ["md"]),
}
WALK_M, MIN_HOURS, DETOUR = 400.0, 10.0, 1.25
INPUTS = ["trips", "speed", "length", "people", "jobs", "nocar"]      # hours is the base of every method
FORMULAS = [[], ["trips"], ["trips", "speed"], ["trips", "speed", "length"], ["trips", "people", "jobs"],
            ["trips", "speed", "length", "people", "jobs"], ["trips", "speed", "nocar", "jobs"], INPUTS]
RIDGES = (0.0, 0.02, 0.1)
MODELS = [{"num_leaves": n, "min_child_samples": m, "rounds": r, "on_formula": f}
          for n, m in ((4, 20), (8, 20), (15, 10)) for r in (100, 300) for f in (False, True)]
SEEDS = 5


# ------------------------------------------------------------------ build


def riders(city: str) -> pl.DataFrame:
    """Riders per route in the month: columns route, riders."""
    R = RAW / "riders"
    if city == "Boston":
        z = zipfile.ZipFile(ROOT / "data/raw/mbta_ridership/mbta_bus_ridership_by_trip.zip")
        d = pl.read_csv(z.read(next(n for n in z.namelist() if n.endswith("Fall_2024.csv"))), infer_schema_length=0)
        days = day_counts(2024, 10)
        d = d.group_by("route_id", "day_type_name").agg(pl.col("boardings").cast(pl.Float64).sum())
        d = d.with_columns(pl.col("day_type_name").replace_strict(days, return_dtype=pl.Float64).alias("n"))
        return d.group_by(pl.col("route_id").alias("route")).agg((pl.col("boardings") * pl.col("n")).sum().alias("riders"))
    if city == "New York":
        n, full = day_counts(2026, 11), {"weekday": 16, "saturday": 4, "sunday": 5}    # see passenger_gate_amendment.json
        d = pl.concat([pl.read_csv(R / f"ny_{k}.csv", infer_schema_length=0).select(pl.col("bus_route").alias("route"), pl.col("riders").cast(pl.Float64) * n[k] / full[k]) for k in n])
        return d.group_by("route").sum()
    if city == "Chicago":
        return pl.read_csv(R / "chicago_2025_04.csv", infer_schema_length=0).select(pl.col("route"), pl.col("monthtotal").cast(pl.Float64).alias("riders"))
    if city == "Pittsburgh":
        d = pl.read_csv(R / "pittsburgh_all.csv", infer_schema_length=0).filter((pl.col("Date_Key") == "202504") & (pl.col("Mode") == "Bus"))
        return d.group_by(pl.col("Route").alias("route")).agg((pl.col("Avg_Riders").cast(pl.Float64) * pl.col("Day_Count").cast(pl.Float64)).sum().alias("riders"))
    if city == "Everett WA":
        d = pl.read_csv(R / "everett_2024.csv").filter(pl.col("_2024") == "April")
        c = [x for x in d.columns if x.startswith("route_")]
        return pl.DataFrame({"route": [x[6:] for x in c], "riders": [float(d[x][0]) for x in c]})
    d = pl.read_csv(R / "central_md_2025.csv", infer_schema_length=0).filter((pl.col("month") == "4") & pl.col("service_route").str.contains(r"^\d+$"))
    return d.select(pl.col("service_route").alias("route"), pl.col("ridership").cast(pl.Float64).alias("riders"))


def day_kind(d: dt.date) -> str:
    return "sunday" if d.weekday() == 6 else "saturday" if d.weekday() == 5 else "weekday"


def day_counts(year: int, month: int) -> dict[str, float]:
    n = {"weekday": 0.0, "saturday": 0.0, "sunday": 0.0}
    for k in range(calendar.monthrange(year, month)[1]):
        n[day_kind(dt.date(year, month, k + 1))] += 1
    return n


def route_key(city: str) -> str:
    return "route_id" if city in ("Boston", "New York", "Chicago") else "route_short_name"


def service(path: Path, year: int, month: int, key: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Monthly trips, hours and km per route, and the stops each route serves.

    Days of the month the timetable does not cover are filled with the average covered day of the same kind.
    """
    z = zipfile.ZipFile(path)
    names = z.namelist()

    def read(n, **kw):
        d = pl.read_csv(io.BytesIO(z.read(n)), infer_schema_length=0, **kw)
        d = d.rename({c: c.strip().lstrip("\ufeff") for c in d.columns})
        return d.with_columns(pl.all().str.strip_chars())

    days = [dt.date(year, month, k + 1) for k in range(calendar.monthrange(year, month)[1])]
    active: dict[dt.date, set] = {d: set() for d in days}
    if "calendar.txt" in names:
        for r in read("calendar.txt").iter_rows(named=True):
            for d in days:
                if r["start_date"] <= d.strftime("%Y%m%d") <= r["end_date"] and r[d.strftime("%A").lower()] == "1":
                    active[d].add(r["service_id"])
    if "calendar_dates.txt" in names:
        by = {d.strftime("%Y%m%d"): d for d in days}
        for r in read("calendar_dates.txt").filter(pl.col("date").is_in(list(by))).iter_rows(named=True):
            (active[by[r["date"]]].add if r["exception_type"] == "1" else active[by[r["date"]]].discard)(r["service_id"])
    routes = read("routes.txt").filter(pl.col("route_type").is_in(["3", "700", "701", "702", "704", "715"])).select("route_id", pl.col(key).alias("route"))
    trips = read("trips.txt").select("trip_id", "route_id", "service_id").join(routes, on="route_id")
    in_use = set(trips["service_id"])
    covered = [d for d in days if active[d] & in_use]
    want, have = day_counts(year, month), {k: sum(day_kind(d) == k for d in covered) for k in ("weekday", "saturday", "sunday")}
    w: dict[str, float] = {}
    for d in covered:
        for s in active[d] & in_use:
            w[s] = w.get(s, 0) + want[day_kind(d)] / have[day_kind(d)]
    trips = trips.join(pl.DataFrame({"service_id": list(w), "days": list(w.values())}, schema={"service_id": pl.String, "days": pl.Float64}), on="service_id")
    stops = read("stops.txt").select("stop_id", pl.col("stop_lat").cast(pl.Float64, strict=False).alias("la"), pl.col("stop_lon").cast(pl.Float64, strict=False).alias("lo"))
    st = read("stop_times.txt", columns=["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"])
    st = st.join(trips.select("trip_id"), on="trip_id", how="semi").join(stops, on="stop_id", how="left")
    sec = lambda c: (lambda h: h.list.get(0).cast(pl.Int32, strict=False) * 3600 + h.list.get(1, null_on_oob=True).cast(pl.Int32, strict=False) * 60)(pl.col(c).str.split(":"))
    st = st.with_columns(pl.col("stop_sequence").cast(pl.Int32), pl.coalesce(sec("departure_time"), sec("arrival_time")).alias("s")).sort("trip_id", "stop_sequence")
    st = st.with_columns(pl.col("la", "lo").diff().over("trip_id").name.prefix("d"))
    km = DETOUR * ((pl.col("dla") * 111.195) ** 2 + (pl.col("dlo") * 111.195 * (pl.col("la") * np.pi / 180).cos()) ** 2).sqrt()
    t = st.group_by("trip_id").agg(((pl.col("s").max() - pl.col("s").min()) / 3600).alias("h"), km.sum().alias("km")).join(trips, on="trip_id")
    if "frequencies.txt" in names:      # headway-based trips stand for several departures
        f = read("frequencies.txt")
        if f.height:
            f = f.group_by("trip_id").agg(((sec("end_time") - sec("start_time")) / pl.col("headway_secs").cast(pl.Float64)).sum().alias("rep"))
            t = t.join(f, on="trip_id", how="left").with_columns((pl.col("days") * pl.col("rep").fill_null(1)).alias("days"))
    out = t.group_by("route").agg(pl.col("days").sum().alias("trips"), (pl.col("h") * pl.col("days")).sum().alias("hours"), (pl.col("km") * pl.col("days")).sum().alias("km"))
    served = st.select("trip_id", "la", "lo").join(trips.select("trip_id", "route"), on="trip_id").select("route", "la", "lo").unique().drop_nulls()
    print(f"   {path.name}: {len(covered)} of {len(days)} days covered, {out.height} bus routes")
    return out, served


def acs(name: str, cols: list[str], states: list[str]) -> pl.DataFrame:
    fips = {"ma": "25", "ny": "36", "il": "17", "pa": "42", "wa": "53", "md": "24"}
    d = pl.scan_csv(RAW / f"census/{name}.dat", separator="|", infer_schema_length=0)
    d = d.filter(pl.col("GEO_ID").str.starts_with("1500000US") & pl.col("GEO_ID").str.slice(9, 2).is_in([fips[s] for s in states]))
    return d.select(pl.col("GEO_ID").str.slice(9).alias("bg"), *[pl.col(c).cast(pl.Float64, strict=False).fill_null(0) for c in cols]).collect()


def blocks(states: list[str]) -> pl.DataFrame:
    """People, no-car households and jobs per Census block. Block-group totals are shared by where workers live."""
    lodes = lambda s, f, k: pl.read_csv(RAW / f"census/{s}_{f}.csv.gz", columns=[k, "C000"], schema_overrides={k: pl.String, "C000": pl.Float64})
    b = pl.concat([pl.read_csv(RAW / f"census/{s}_xwalk.csv.gz", columns=["tabblk2020", "blklatdd", "blklondd"], infer_schema_length=0) for s in states])
    b = b.select(pl.col("tabblk2020").alias("b"), pl.col("blklatdd").cast(pl.Float64).alias("la"), pl.col("blklondd").cast(pl.Float64).alias("lo"))
    b = b.join(pl.concat([lodes(s, "wac", "w_geocode") for s in states]).rename({"w_geocode": "b", "C000": "jobs"}), on="b", how="left")
    b = b.join(pl.concat([lodes(s, "rac", "h_geocode") for s in states]).rename({"h_geocode": "b", "C000": "res"}), on="b", how="left").fill_null(0)
    b = b.with_columns(pl.col("b").str.slice(0, 12).alias("bg")).with_columns((pl.col("res") + 0.01).alias("res"))
    share = pl.col("res") / pl.col("res").sum().over("bg")
    b = b.join(acs("b01003", ["B01003_E001"], states), on="bg", how="left").join(acs("b25044", ["B25044_E003", "B25044_E010"], states), on="bg", how="left").fill_null(0)
    return b.select("la", "lo", "jobs", (share * pl.col("B01003_E001")).alias("people"), (share * (pl.col("B25044_E003") + pl.col("B25044_E010"))).alias("nocar"))


def nearby(served: pl.DataFrame, b: pl.DataFrame) -> pl.DataFrame:
    """People, jobs and no-car households in blocks whose centre is within WALK_M of any stop of the route."""
    c = np.cos(np.radians(served["la"].mean())) * 111_195
    tree = cKDTree(np.c_[b["lo"].to_numpy() * c, b["la"].to_numpy() * 111_195])
    v, rows = b.select("people", "jobs", "nocar").to_numpy(), []
    for (r,), g in served.group_by("route"):
        i = np.unique(np.concatenate([np.asarray(x, int) for x in tree.query_ball_point(np.c_[g["lo"].to_numpy() * c, g["la"].to_numpy() * 111_195], WALK_M)] or [np.empty(0, int)]))
        rows.append((r, *v[i].sum(0), g.height))
    return pl.DataFrame(rows, orient="row", schema={"route": pl.String, "people": pl.Float64, "jobs": pl.Float64, "nocar": pl.Float64, "stops": pl.Int64})


def same_name(city: str, col: str) -> pl.Expr:
    """New York writes Select Bus routes as M15+ in one file and M15-SBS in the other."""
    e = pl.col(col).str.strip_chars().str.to_uppercase()
    return e.str.replace(r"(\+|-SBS| SBS)$", "+") if city == "New York" else e


def build_city(city: str) -> pl.DataFrame:
    feeds, (y, m), states = CITIES[city]
    print(city)
    parts = [service(f, y, m, route_key(city)) for f in feeds]
    s = pl.concat([p[0] for p in parts]).with_columns(same_name(city, "route")).group_by("route").sum()
    served = pl.concat([p[1] for p in parts]).with_columns(same_name(city, "route")).unique()
    r = riders(city).with_columns(same_name(city, "route")).group_by("route").sum().filter(pl.col("riders") > 0)
    d = r.join(s, on="route", how="inner").join(nearby(served, blocks(states)), on="route", how="left").filter(pl.col("hours") >= MIN_HOURS)
    lost = r.join(d, on="route", how="anti")
    print(f"   matched {d.height} of {r.height} routes, {100 * d['riders'].sum() / r['riders'].sum():.1f}% of riders; unmatched: {lost.sort('riders', descending=True)['route'].to_list()[:12]}")
    print(f"   {d['riders'].sum() / d['hours'].sum():.1f} riders per service hour, {d['km'].sum() / d['hours'].sum():.1f} km/h, no people nearby: {(d['people'] < 1).sum()} routes")
    return d.with_columns(pl.lit(city).alias("city"))


# ------------------------------------------------------------------ test


def prepare(d: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Inputs and target as logs, relative to the city's hours-weighted mean. The target city mean only uses riders of that city,
    and is never used for predictions: they are scaled to the known total instead."""
    d = d.with_columns((pl.col("km") / pl.col("hours")).alias("speed"), (pl.col("km") / pl.col("trips")).alias("length"))
    X = np.log(np.maximum(d.select(INPUTS).to_numpy().astype(float), [1, 1, 0.1, 10, 10, 1]))
    h, r, c = d["hours"].to_numpy(), d["riders"].to_numpy(), d["city"].to_numpy()
    y, w = np.log(r / h), np.empty(len(h))
    for k in np.unique(c):
        i = c == k
        w[i] = h[i] / h[i].sum()
        X[i] -= w[i] @ X[i]
        y[i] -= w[i] @ y[i]
    return X, y, w, h, r


def to_riders(rel: np.ndarray, h: np.ndarray, total: float) -> np.ndarray:
    p = h * np.exp(rel - rel.max())
    return p * total / p.sum()


def fit_formula(X, y, w, cols, ridge):
    k = [INPUTS.index(c) for c in cols]
    A = np.column_stack([np.ones(len(y)), X[:, k]])
    P = ridge * w.sum() * np.eye(A.shape[1]); P[0, 0] = 0
    b = np.linalg.lstsq(A.T @ (A * w[:, None]) + P, A.T @ (y * w), rcond=None)[0]
    return lambda Z: np.column_stack([np.ones(len(Z)), Z[:, k]]) @ b


def fit_model(X, y, w, cfg, formula):
    base = fit_formula(X, y, w, *formula) if cfg["on_formula"] else (lambda Z: np.zeros(len(Z)))
    p = dict(objective="l2", learning_rate=0.03, num_leaves=cfg["num_leaves"], min_child_samples=cfg["min_child_samples"], bagging_fraction=0.8,
             bagging_freq=1, feature_fraction=0.8, lambda_l2=0.01, min_sum_hessian_in_leaf=0, num_threads=2, verbose=-1, deterministic=True, force_row_wise=True)
    m = [lgb.train({**p, "seed": s}, lgb.Dataset(X, y - base(X), weight=w * len(w) / w.sum()), cfg["rounds"]) for s in range(SEEDS)]
    return lambda Z: base(Z) + np.mean([k.predict(Z) for k in m], 0)


def wape(p, r):
    return np.abs(p - r).sum() / r.sum()


def choose(X, y, w, h, r, c, options, fit):
    """Leave one training city out at a time; pick the option with the lowest average city error."""
    score = []
    for o in options:
        e = []
        for k in np.unique(c):
            a, b = c != k, c == k
            e.append(wape(to_riders(fit(X[a], y[a], w[a], o)(X[b]), h[b], r[b].sum()), r[b]))
        score.append(np.mean(e))
    return options[int(np.argmin(score))]


def run_city(d: pl.DataFrame, city: str) -> tuple[pl.DataFrame, dict]:
    X, y, w, h, r = prepare(d)
    c = d["city"].to_numpy()
    a, b = c != city, c == city
    T = (X[a], y[a], w[a], h[a], r[a], c[a])
    ff = lambda X, y, w, o: fit_formula(X, y, w, *o)
    formula = choose(*T, [(f, g) for f in FORMULAS for g in (RIDGES if f else RIDGES[:1])], ff)
    timetable = choose(*T, [(f, g) for f in FORMULAS[:4] for g in (RIDGES if f else RIDGES[:1])], ff)
    cfg = choose(*T, MODELS, lambda X, y, w, o: fit_model(X, y, w, o, formula))
    pred = {"Share by service hours": np.zeros(b.sum()), "Formula, timetable only": fit_formula(*T[:3], *timetable)(X[b]),
            "Best simple formula": fit_formula(*T[:3], *formula)(X[b]), "Full formula": fit_formula(*T[:3], INPUTS, 0.02)(X[b]), "ML model": fit_model(*T[:3], cfg, formula)(X[b])}
    out = d.filter(pl.Series(b)).select("city", "route", "riders", "hours").with_columns(*[pl.Series(k, to_riders(v, h[b], r[b].sum())) for k, v in pred.items()])
    return out, {"city": city, "formula": formula, "model": cfg}


METHODS = ["Share by service hours", "Formula, timetable only", "Best simple formula", "Full formula", "ML model"]


def judge(p: pl.DataFrame, draws: int = 4000) -> tuple[pl.DataFrame, dict]:
    cities = p["city"].unique(maintain_order=True).to_list()
    err, tot = {}, {}
    for k in cities:
        q = p.filter(pl.col("city") == k)
        err[k], tot[k] = np.column_stack([np.abs(q[m].to_numpy() - q["riders"].to_numpy()) for m in METHODS]), q["riders"].to_numpy()
    E = np.array([err[k].sum(0) / tot[k].sum() for k in cities])
    rng, B = np.random.default_rng(0), np.empty((draws, len(METHODS)))
    pick = {k: rng.integers(0, len(tot[k]), (draws, len(tot[k]))) for k in cities}
    B = np.mean([err[k][pick[k]].sum(1) / tot[k][pick[k]].sum(1)[:, None] for k in cities], 0)
    i, j = METHODS.index("ML model"), METHODS.index("Best simple formula")
    ch, ci = E.mean(0)[i] / E.mean(0)[j] - 1, np.percentile(B[:, i] / B[:, j] - 1, [2.5, 97.5])
    wins = int((E[:, i] < E[:, j]).sum())
    t = pl.DataFrame({"city": [*cities, "AVERAGE"], "routes": [*[len(tot[k]) for k in cities], sum(map(len, tot.values()))],
                      **{m: np.round(100 * np.append(E[:, n], E[:, n].mean()), 1) for n, m in enumerate(METHODS)}})
    v = {"spec": SPEC_SHA, "change_pct": round(100 * ch, 1), "interval_pct": [round(100 * x, 1) for x in ci], "cities_won": wins,
         "at_least_10pct": bool(ch <= -0.10), "interval_below_0": bool(ci[1] < 0), "won_4_of_6": wins >= 4}
    v["GO"] = v["at_least_10pct"] and v["interval_below_0"] and v["won_4_of_6"]
    return t, v


def test() -> None:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    assert hashlib.sha256(SPEC.read_bytes()).hexdigest() == SPEC_SHA, "the pass mark was edited after it was agreed"
    d = pl.concat([pl.read_parquet(f) for f in sorted(OUT.glob("pax_routes_*.parquet"))])
    assert set(d["city"]) == set(CITIES), "a city is missing"
    with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn")) as ex:   # polars hangs in forked workers
        res = list(ex.map(run_city, [d] * 6, CITIES))
    p = pl.concat([x[0] for x in res])
    t, v = judge(p)
    p.write_csv(OUT / "passenger_gate_predictions.csv"); t.write_csv(OUT / "passenger_gate_results.csv")
    (OUT / "passenger_gate_verdict.json").write_text(json.dumps({**v, "choices": [x[1] for x in res]}, indent=1))
    with pl.Config(tbl_cols=-1, tbl_width_chars=160, tbl_hide_column_data_types=True, tbl_hide_dataframe_shape=True):
        print(t)
    for x in res:
        print(x[1])
    print("VERDICT:", v)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        for city in sys.argv[2:] or CITIES:
            build_city(city).write_parquet(OUT / f"pax_routes_{city.replace(' ', '_')}.parquet")
    else:
        test()
