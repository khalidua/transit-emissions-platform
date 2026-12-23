"""Go/no-go test for AI 2 replacement idea 1 (real-world fuel). Pass mark: src/ai2/fuel_gate_spec.json.

    python -m src.ai2.fuel_gate build   # raw bus logs -> one row per road cell crossed
    python -m src.ai2.fuel_gate test unseen_days    # also: unseen_bus, unseen_area (extra); can run side by side
    python -m src.ai2.fuel_gate verdict             # compare with the pass mark

Design (fixed before any result was seen):
* A row is one crossing of a ~200 m map cell in one of 4 headings. Long stops (over 3 minutes without moving) are
  taken out with their fuel: gtfs2emis covers driving, not layovers.
* Expected time = distance x the median pace of the same cell and heading in the TRAINING data. For training rows it
  comes from other days, so the model learns with the same quality of expected time it gets when tested.
* The model predicts a correction: fuel / (speed-curve fuel). Prediction = speed-curve fuel x correction.
* The model size is chosen inside the training data only.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/hdemma_carta"
ELEV = ROOT / "data/raw/elevation"
OUT = ROOT / "data/interim/ai2_replacement"
SPEC = Path(__file__).with_name("fuel_gate_spec.json")
SPEC_SHA = "2da815cd2ab360d519f5cdc20c26ea3155bcdb5fa7399c729e9c06eb54cbaeee"

BUSES = (149, 150)   # bus 148 has no fuel readings: see fuel_gate_amendment.json
M_LAT, M_LON = 111_195.0, 111_195.0 * np.cos(np.radians(35.05))
CELL_M, GAP_S, LAYOVER_S, STILL_M, STRETCH_M = 200.0, 30.0, 180.0, 25.0, 12_000.0
MAX_KMH = 120.0
ROADS = ("motorway", "trunk", "primary", "secondary", "tertiary", "residential", "unclassified", "service")
FEATURES = ["log_dist", "exp_kmh", "climb", "descent", "net_grade", "hour", "weekend", "road"]
WITHOUT = {"hills": ["climb", "descent", "net_grade"], "hour and weekend": ["hour", "weekend"], "road type": ["road"], "distance": ["log_dist"]}
CONFIGS = ({"num_leaves": 7, "min_child_samples": 400}, {"num_leaves": 15, "min_child_samples": 200},
           {"num_leaves": 31, "min_child_samples": 100})
PARAMS = dict(objective="l2", learning_rate=0.05, feature_fraction=0.8, lambda_l2=5.0, num_threads=4, verbose=-1, seed=0,
              deterministic=True, force_row_wise=True)
ROUNDS, FOLDS, INNER = 200, 5, 4


# ------------------------------------------------------------------ build


def read_log(path: Path) -> pl.DataFrame:
    d = pl.read_csv(path, infer_schema_length=0, truncate_ragged_lines=True, low_memory=True)
    d.columns = ["ms", "local", "fuel", "level", "lat", "lon"][: d.width]
    return d.select(pl.col("ms").cast(pl.Int64, strict=False), "local",
                    *[pl.col(c).cast(pl.Float64, strict=False) for c in ("fuel", "lat", "lon")]).drop_nulls("ms").sort("ms")


def points(d: pl.DataFrame) -> pl.DataFrame:
    """GPS fixes with the fuel counter interpolated onto them (only between readings at most GAP_S apart)."""
    f = d.filter(pl.col("fuel") > 0).select("ms", "fuel").unique("ms", keep="last").sort("ms")
    f = f.filter(pl.col("fuel") >= pl.col("fuel").cum_max())          # the counter never runs backwards
    g = d.filter(pl.col("lat").is_between(34.9, 35.2) & pl.col("lon").is_between(-85.5, -85.0))
    g = g.select("ms", "local", "lat", "lon").unique("ms", keep="last").sort("ms")
    t, ft = g["ms"].to_numpy(), f["ms"].to_numpy()
    i = np.clip(np.searchsorted(ft, t), 1, len(ft) - 1)
    near = (ft[i] - ft[i - 1] <= GAP_S * 1000) & (t >= ft[i - 1]) & (t <= ft[i])
    return g.with_columns(pl.Series("fuel", np.interp(t, ft, f["fuel"].to_numpy())), pl.Series("fuel_ok", near))


def crossings(p: pl.DataFrame, bus: int, elevation) -> pl.DataFrame:
    """Cut the GPS track into crossings of (cell, heading), dropping gaps, jumps and long stops."""
    t = p["ms"].to_numpy() / 1000
    x, y = p["lon"].to_numpy() * M_LON, p["lat"].to_numpy() * M_LAT
    fuel, ok = p["fuel"].to_numpy(), p["fuel_ok"].to_numpy()
    n = len(t)
    # long stops: the bus stays within STILL_M of an anchor point for LAYOVER_S or more
    still, a = np.zeros(n, bool), 0
    for i in range(1, n + 1):
        if i == n or np.hypot(x[i] - x[a], y[i] - y[a]) > STILL_M or t[i] - t[i - 1] > GAP_S:
            if t[i - 1] - t[a] >= LAYOVER_S:
                still[a:i] = True
            a = i
    dt, step = np.diff(t), np.hypot(np.diff(x), np.diff(y))
    good = (dt <= GAP_S) & (step <= MAX_KMH / 3.6 * np.maximum(dt, 1) + 20) & ok[:-1] & ok[1:] & ~(still[:-1] & still[1:])
    step = np.where(step < 1.5, 0, step)                              # GPS jitter while standing
    # heading from the track about 50 m around each step, so jitter does not flip it
    run = np.concatenate([[0], np.cumsum(np.where(good, step, 0))])
    lo = np.searchsorted(run, run[:-1] - 25).clip(0, n - 1)
    hi = np.searchsorted(run, run[:-1] + 25).clip(0, n - 1)
    head = (np.degrees(np.arctan2(y[hi] - y[lo], x[hi] - x[lo])) // 90).astype(int)
    cx, cy = (x[:-1] // CELL_M).astype(int), (y[:-1] // CELL_M).astype(int)
    new = np.concatenate([[True], (cx[1:] != cx[:-1]) | (cy[1:] != cy[:-1]) | (head[1:] != head[:-1]) | ~good[:-1]])
    z = elevation(p["lat"].to_numpy(), p["lon"].to_numpy())
    local = p["local"]
    s = pl.DataFrame({"run": np.cumsum(new), "cx": cx, "cy": cy, "head": head, "m": step, "s": dt, "gal": np.diff(fuel),
                      "x": (x[:-1] + x[1:]) / 2, "y": (y[:-1] + y[1:]) / 2, "z": z[:-1], "t": t[:-1],
                      "day": local.str.slice(0, 10)[:-1], "hour": local.str.slice(11, 2).cast(pl.Int32)[:-1]}).filter(pl.Series(good))
    r = s.group_by("run", maintain_order=True).agg(
        pl.col("cx", "cy", "head", "day", "hour", "t").first(), pl.col("m", "s", "gal").sum(), pl.col("x", "y").mean(),
        pl.col("z").first().alias("z0"), pl.col("z").last().alias("z1"))
    r = r.filter((pl.col("m") >= 30) & (pl.col("gal") >= 0) & (pl.col("s") > 0))
    return r.with_columns(pl.lit(bus).alias("bus"), (pl.col("z1") - pl.col("z0")).clip(0).alias("climb"),
                          (pl.col("z0") - pl.col("z1")).clip(0).alias("descent"),
                          ((pl.col("z1") - pl.col("z0")) / pl.col("m")).clip(-0.15, 0.15).alias("net_grade")).drop("z0", "z1", "run")


def elevation_model():
    """Ground height from SRTM-style tiles (3601 x 3601, about 30 m), smoothed over 5 x 5 cells to calm the noise."""
    from scipy.ndimage import uniform_filter
    tiles = {}
    for lat in (34, 35):
        raw = gzip.decompress((ELEV / f"N{lat}W086.hgt.gz").read_bytes())
        tiles[lat] = uniform_filter(np.frombuffer(raw, ">i2").reshape(3601, 3601).astype(np.float32), 5)

    def z(la, lo):
        out = np.empty(len(la), np.float32)
        for lat, a in tiles.items():
            k = np.floor(la) == lat
            r, c = (lat + 1 - la[k]) * 3600, (lo[k] + 86) * 3600
            r0, c0 = np.clip(r.astype(int), 0, 3599), np.clip(c.astype(int), 0, 3599)
            fr, fc = r - r0, c - c0
            out[k] = (a[r0, c0] * (1 - fr) * (1 - fc) + a[r0 + 1, c0] * fr * (1 - fc)
                      + a[r0, c0 + 1] * (1 - fr) * fc + a[r0 + 1, c0 + 1] * fr * fc)
        return out
    return z


def road_types(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Nearest OpenStreetMap road class; -1 if none within 60 m."""
    xs, ys, cs = [], [], []
    for w in json.loads((RAW / "osm_roads.json").read_text())["elements"]:
        c = ROADS.index(w["tags"]["highway"].replace("_link", ""))
        g = np.array([(q["lon"] * M_LON, q["lat"] * M_LAT) for q in w["geometry"]])
        for (x0, y0), (x1, y1) in zip(g[:-1], g[1:]):
            k = np.linspace(0, 1, max(2, int(np.hypot(x1 - x0, y1 - y0) // 15) + 1))
            xs.append(x0 + k * (x1 - x0)); ys.append(y0 + k * (y1 - y0)); cs.append(np.full(len(k), c))
    dist, i = cKDTree(np.c_[np.concatenate(xs), np.concatenate(ys)]).query(np.c_[x, y])
    return np.where(dist <= 60, np.concatenate(cs)[i], -1)


def build() -> None:
    z, parts = elevation_model(), []
    for b in BUSES:
        p = points(read_log(RAW / f"Gillig{b}.csv"))
        c = crossings(p, b, z)
        print(f"bus {b}: {p.height:,} GPS fixes -> {c.height:,} crossings, {c['m'].sum() / 1000:,.0f} km, {c['s'].sum() / 3600:.0f} h, "
              f"{c['gal'].sum():.0f} gal, {c['m'].sum() / 1609.344 / max(c['gal'].sum(), 1e-9):.2f} mpg, {c['day'].n_unique()} days", flush=True)
        parts.append(c)
    d = pl.concat(parts)
    d = d.with_columns(pl.Series("road", road_types(d["x"].to_numpy(), d["y"].to_numpy())),
                       (pl.col("day").str.to_date().dt.weekday() >= 6).cast(pl.Int8).alias("weekend")).sort("bus", "t")
    # stretches of about 12 km inside each bus-day
    d = d.with_columns((pl.col("m").cum_sum().over("bus", "day") // STRETCH_M).cast(pl.Int32).alias("part"))
    d.write_parquet(OUT / "crossings.parquet")
    print(d.height, "crossings,", d.select("bus", "day").n_unique(), "bus-days,", d.select("bus", "day", "part").n_unique(), "stretches")


# ------------------------------------------------------------------ test


def expected_pace(hist: pl.DataFrame, rows: pl.DataFrame) -> np.ndarray:
    """Median seconds per metre at the same place in `hist`: cell + heading (5+ crossings), else cell, else road type, else all."""
    h = hist.with_columns((pl.col("s") / pl.col("m")).alias("pace"))
    out = rows.select("cx", "cy", "head", "road")
    for name, keys in (("a", ["cx", "cy", "head"]), ("b", ["cx", "cy"]), ("c", ["road"])):
        g = h.group_by(keys).agg(pl.col("pace").median().alias(name), pl.len().alias("n" + name))
        out = out.join(g.filter(pl.col("n" + name) >= 5), on=keys, how="left", maintain_order="left")
    return out.select(pl.coalesce("a", "b", "c", pl.lit(h["pace"].median())))[:, 0].to_numpy()


def features(d: pl.DataFrame, pace: np.ndarray) -> np.ndarray:
    f = d.with_columns(pl.col("m").log().alias("log_dist"), pl.Series("exp_kmh", 3.6 / pace))
    return f.select(FEATURES).to_numpy().astype(np.float64)


class Curve:
    """Fuel per metre by speed bin (16 equal-sized bins)."""

    def __init__(self, kmh, m, gal):
        self.e = np.unique(np.quantile(kmh, np.linspace(0, 1, 17)))[1:-1]
        b, k = np.digitize(kmh, self.e), len(self.e) + 1
        self.r = np.bincount(b, gal, k) / np.maximum(np.bincount(b, m, k), 1e-9)

    def __call__(self, kmh, m):
        return m * self.r[np.digitize(kmh, self.e)]


def day_folds(days: np.ndarray, k: int) -> np.ndarray:
    """Contiguous blocks of calendar days."""
    u = np.unique(days)
    return (np.searchsorted(u, days) * k // len(u)).astype(int)


def fit_predict(tr: pl.DataFrame, te: pl.DataFrame, known: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Every method for one split. `known` = pace of the test rows when the expected time comes from elsewhere."""
    m, gal, days = tr["m"].to_numpy(), tr["gal"].to_numpy(), tr["day"].to_numpy()
    mt = te["m"].to_numpy()
    inner = day_folds(days, INNER)
    pace = np.empty(len(m))
    for f in range(INNER):                                            # expected time for training rows: other days only
        k = inner == f
        pace[k] = expected_pace(tr.filter(pl.Series(~k)), tr.filter(pl.Series(k)))
    pt = expected_pace(tr, te) if known is None else known
    X, Xt, v, vt = features(tr, pace), features(te, pt), 3.6 / pace, 3.6 / pt
    curve = Curve(v, m, gal)
    out = {"Fixed fuel per km": mt * gal.sum() / m.sum(), "Speed curve": curve(vt, mt)}

    def train(X, base, y, cfg, names=FEATURES):
        cat = [names.index("road")] if "road" in names else []
        return lgb.train({**PARAMS, **cfg}, lgb.Dataset(X, y / base, weight=base, categorical_feature=cat), ROUNDS)

    X[:, -1] += 1; Xt[:, -1] += 1                                     # road class -1 -> 0 (categories must not be negative)
    group = np.unique(np.char.add(tr["bus"].cast(pl.String).to_numpy().astype(str), np.char.add(days.astype(str), tr["part"].cast(pl.String).to_numpy().astype(str))), return_inverse=True)[1]
    score = []
    for cfg in CONFIGS:
        p = np.empty(len(m))
        for f in range(INNER):
            a, b = inner != f, inner == f
            c = Curve(v[a], m[a], gal[a])
            p[b] = c(v[b], m[b]) * train(X[a], c(v[a], m[a]), gal[a], cfg).predict(X[b])
        score.append(np.abs(np.bincount(group, p) - np.bincount(group, gal)).sum())
    cfg = CONFIGS[int(np.argmin(score))]
    out["ML correction"] = out["Speed curve"] * train(X, curve(v, m), gal, cfg).predict(Xt)

    # references only, not part of the gate
    A = lambda q, pc: np.c_[q["m"].to_numpy(), q["m"].to_numpy() * pc, q["climb"].to_numpy(), q["descent"].to_numpy()]
    out["Simple formula: distance, time, hills*"] = A(te, pt) @ np.linalg.lstsq(A(tr, pace), gal, rcond=None)[0]
    # the toughest simple rules: the same curve or formula, times one factor per hour (weekday / weekend)
    key = lambda q: q["hour"].to_numpy() + 24 * q["weekend"].to_numpy()
    for name, p_tr, p_te in (("Speed curve", curve(v, m), out["Speed curve"]),
                             ("Simple formula", A(tr, pace) @ np.linalg.lstsq(A(tr, pace), gal, rcond=None)[0], out["Simple formula: distance, time, hills*"])):
        num, den = np.bincount(key(tr), gal, 48), np.bincount(key(tr), p_tr, 48)
        out[f"{name} x hour factor*"] = p_te * ((num + 0.5) / (den + 0.5))[key(te)]   # 0.5 gal of shrinkage for thin hours
    for what, cols in WITHOUT.items():
        keep = [i for i, c in enumerate(FEATURES) if c not in cols]
        out[f"ML without {what}*"] = out["Speed curve"] * train(X[:, keep], curve(v, m), gal, cfg, [FEATURES[i] for i in keep]).predict(Xt[:, keep])
    va, vta = 3.6 * m / tr["s"].to_numpy(), 3.6 * mt / te["s"].to_numpy()
    ca = Curve(va, m, gal)
    out["Speed curve, actual time*"] = ca(vta, mt)
    Xa, Xta = X.copy(), Xt.copy()
    Xa[:, 1], Xta[:, 1] = va, vta
    out["ML correction, actual time*"] = out["Speed curve, actual time*"] * train(Xa, ca(va, m), gal, cfg).predict(Xta)
    r = tr.group_by("cx", "cy", "head").agg((pl.col("gal").sum() / pl.col("m").sum()).alias("r"), pl.len().alias("n")).filter(pl.col("n") >= 5)
    r = te.select("cx", "cy", "head").join(r, on=["cx", "cy", "head"], how="left", maintain_order="left")["r"].to_numpy()
    out["Past fuel at the same place*"] = np.where(np.isnan(r), out["Speed curve"], mt * np.nan_to_num(r))
    out["_config"] = np.full(len(mt), CONFIGS.index(cfg))
    return out


def summarise(d: pl.DataFrame, pred: dict[str, np.ndarray], base: str = "Speed curve") -> pl.DataFrame:
    keys = ["bus", "day", "part"]
    names = [k for k in pred if not k.startswith("_")]
    g = d.select(*keys, "gal").with_columns(*[pl.Series(k, pred[k]) for k in names]).group_by(keys, maintain_order=True).agg(pl.exclude(keys).sum())
    e = g.select("bus", "day", *[(pl.col(k) - pl.col("gal")).abs().alias(k) for k in names]).group_by("bus", "day", maintain_order=True).sum()
    total, pick = g["gal"].sum(), np.random.default_rng(0).integers(0, e.height, (4000, e.height))
    b = e[base].to_numpy()[pick].sum(1)
    rows = []
    for k in names:
        lo, hi = np.percentile(e[k].to_numpy()[pick].sum(1) / b - 1, [2.5, 97.5]) * 100
        rows.append({"method": k, "error_pct": 100 * e[k].sum() / total, "vs_curve_pct": 100 * (e[k].sum() / e[base].sum() - 1),
                     "ci_low": lo, "ci_high": hi, "bias_pct": 100 * (g[k].sum() / total - 1)})
    return pl.DataFrame(rows).with_columns(pl.exclude("method").round(1))


def cross(d: pl.DataFrame, fold: np.ndarray, speed_all: bool = False) -> dict[str, np.ndarray]:
    pred: dict[str, np.ndarray] = {}
    pace = np.empty(len(fold))
    if speed_all:                                                     # expected time known everywhere, always from other days;
        days = day_folds(d["day"].to_numpy(), FOLDS)                  # only the fuel model is blind to the area
        for f in range(FOLDS):
            k = days == f
            pace[k] = expected_pace(d.filter(pl.Series(~k)), d.filter(pl.Series(k)))
    for f in np.unique(fold):
        te = fold == f
        known = pace[te] if speed_all else None
        for k, v in fit_predict(d.filter(pl.Series(~te)), d.filter(pl.Series(te)), known).items():
            pred.setdefault(k, np.empty(len(fold)))[te] = v
    return pred


def test(name: str) -> None:
    assert hashlib.sha256(SPEC.read_bytes()).hexdigest() == SPEC_SHA, "the pass mark was edited after it was agreed"
    d = pl.read_parquet(OUT / "crossings.parquet")
    if name == "unseen_days":
        fold = day_folds(d["day"].to_numpy(), FOLDS)
    elif name == "unseen_bus":
        fold = d["bus"].to_numpy()
    else:                                                             # unseen_area: strips of map columns with equal data
        col = d.group_by("cx").len().sort("cx").with_columns(((pl.col("len").cum_sum() - 1) * FOLDS // d.height).alias("a"))
        fold = d.join(col, on="cx", how="left", maintain_order="left")["a"].to_numpy()
    pred = cross(d, fold, speed_all=name == "unseen_area")
    r = [summarise(d, pred).with_columns(pl.lit(name).alias("test"), pl.lit("all").alias("part"))]
    for rule in ("Speed curve x hour factor*", "Simple formula x hour factor*"):
        z = summarise(d, pred, base=rule).filter(pl.col("method") == "ML correction").row(0, named=True)
        print(f"{name}: ML vs '{rule[:-1]}': {z['vs_curve_pct']}% [{z['ci_low']}, {z['ci_high']}]", flush=True)
    for f in np.unique(fold):
        k = fold == f
        r.append(summarise(d.filter(pl.Series(k)), {n: v[k] for n, v in pred.items()}).with_columns(pl.lit(name).alias("test"), pl.lit(str(f)).alias("part")))
    pl.concat(r).write_csv(OUT / f"fuel_gate_{name}.csv")
    print(f"{name}: done, model sizes chosen {sorted(set(pred['_config'].astype(int)))}", flush=True)


def verdict() -> None:
    v = {}
    for name in ("unseen_days", "unseen_bus", "unseen_area"):
        r = pl.read_csv(OUT / f"fuel_gate_{name}.csv", schema_overrides={"part": pl.String})
        print(f"\n== {name}" + (" (extra, not in the gate)" if name == "unseen_area" else ""))
        with pl.Config(tbl_rows=20, tbl_width_chars=120, fmt_str_lengths=40, tbl_hide_column_data_types=True, tbl_hide_dataframe_shape=True):
            print(r.filter(pl.col("part") == "all").drop("test", "part"))
            print(r.filter((pl.col("part") != "all") & (pl.col("method") == "ML correction")).drop("test", "method"))
        ml = r.filter((pl.col("part") == "all") & (pl.col("method") == "ML correction")).row(0, named=True)
        if name != "unseen_area":
            v[name] = bool(ml["vs_curve_pct"] <= -10 and ml["ci_high"] < 0)
    (OUT / "fuel_gate_verdict.json").write_text(json.dumps({"spec": SPEC_SHA, **v, "GO": all(v.values())}, indent=1))
    print("\nVERDICT:", {k: "pass" if x else "fail" for k, x in v.items()}, "->", "GO" if all(v.values()) else "NO-GO")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    elif sys.argv[1] == "verdict":
        verdict()
    else:
        test(sys.argv[2])
