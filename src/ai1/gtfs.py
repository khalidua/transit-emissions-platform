"""MBTA GTFS archive feeds: which feed is valid on a date, and road distances between timepoints.

Distances are computed once per *trip pattern* (route, direction, ordered list of timepoint stops) per feed:
1. Pick the GTFS shape: among the route+direction's shapes, those whose trips serve the pattern's stops in order
   ("stop_sequence"); the shape with the most trips wins. If none does, any route+direction shape on which all
   stops lie within MAX_OFFSET_M in order ("geometric").
2. Project the stops onto the shape *in order* (dynamic programming over candidate positions), so loop routes
   whose first and last stop coincide are measured correctly.
3. Segment distance = difference of the positions along the shape.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from src.common.provenance import INTERIM, RAW

FEED_DIR = RAW / "gtfs_archive"
FEED_INDEX = INTERIM / "gtfs_archive_feeds_matched.csv"
MAX_OFFSET_M = 60.0      # a stop must lie within this distance of the shape
MAX_CANDIDATES = 6       # positions considered per stop (loops pass a stop more than once)
BACKTRACK_TOL_M = 1.0    # numerical tolerance for "later along the shape"

LAT0 = 42.35  # local equirectangular projection; error < 0.1% across the MBTA area


def to_xy(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    return np.column_stack([(lon + 71.06) * np.cos(np.radians(LAT0)) * 111_320, (lat - LAT0) * 110_574])


# ---------------------------------------------------------------- feed index
def feed_index() -> pl.DataFrame:
    """One row per archive feed: feed (YYYYMMDD key), start, end (inclusive), url."""
    return (pl.read_csv(FEED_INDEX)
              .select(feed=pl.col("archive_url").str.extract(r"/(\d{8})\.zip$"),
                      start=pl.col("start").str.to_date(), end=pl.col("end").str.to_date(),
                      url="archive_url")
              .sort("start"))


def assign_feed(dates: pl.Series) -> pl.Series:
    """The archive feed valid on each service date (null if no feed covers it)."""
    idx = feed_index()
    d = pl.DataFrame({"service_date": dates.unique().sort()})
    m = d.join_asof(idx.select("start", "end", "feed"), left_on="service_date", right_on="start", strategy="backward")
    m = m.with_columns(feed=pl.when(pl.col("service_date") <= pl.col("end")).then("feed"))
    return pl.DataFrame({"service_date": dates}).join(m.select("service_date", "feed"), on="service_date", how="left")["feed"]


def feed_path(feed: str) -> Path:
    return FEED_DIR / f"{feed}.zip"


def available_feeds() -> set[str]:
    return {p.stem for p in FEED_DIR.glob("*.zip")}


def feed_for_dates(dates: pl.Series) -> pl.DataFrame:
    """service_date -> feed actually used, and whether it is the feed valid that day (feed_exact).
    If the valid feed has not been downloaded, the available feed closest in time is used instead; rebuild with
    --force once it is downloaded."""
    idx = feed_index()
    have = idx.filter(pl.col("feed").is_in(list(available_feeds())))
    if have.height == 0:
        raise FileNotFoundError(f"no GTFS feeds in {FEED_DIR}; run: python -m src.ai1.gtfs download")
    uniq = dates.unique()
    exact, avail = assign_feed(uniq), available_feeds()
    rows = []
    for d, f in zip(uniq.to_list(), exact.to_list()):
        if f in avail:
            rows.append((d, f, True)); continue
        gap = have.select("feed", g=pl.max_horizontal((pl.lit(d) - pl.col("end")).dt.total_days(),
                                                   (pl.col("start") - pl.lit(d)).dt.total_days(), pl.lit(0)))
        rows.append((d, gap.sort("g")["feed"][0], False))
    return pl.DataFrame(rows, schema={"service_date": pl.Date, "feed": pl.String, "feed_exact": pl.Boolean}, orient="row")


def rating_feeds() -> list[str]:
    """One feed from the middle of each MBTA service rating (Winter 2022, Spring 2022, ...)."""
    f = pl.read_csv(FEED_INDEX).with_columns(rating=pl.col("feed_version").str.extract(r"^([A-Za-z]+ \d{4})"),
                                            feed=pl.col("archive_url").str.extract(r"/(\d{8})\.zip$"))
    return f.group_by("rating").agg(pl.col("feed").sort().get(pl.len() // 2))["feed"].sort().to_list()


def download(feeds: list[str], timeout: int = 60) -> list[str]:
    """Download missing feeds as received (atomic: .part then rename, zip checked). Returns the failures."""
    FEED_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    for i, f in enumerate(feeds, 1):
        p = feed_path(f)
        if p.exists():
            continue
        tmp = p.with_suffix(".zip.part")
        try:
            with urllib.request.urlopen(f"https://cdn.mbtace.com/archive/{f}.zip", timeout=timeout) as r, open(tmp, "wb") as out:
                while chunk := r.read(1 << 20):
                    out.write(chunk)
            if zipfile.ZipFile(tmp).testzip() is not None:
                raise zipfile.BadZipFile("corrupt member")
            tmp.replace(p)
            print(f"[{i}/{len(feeds)}] {f} ok", flush=True)
        except Exception as e:  # network errors: keep going, report at the end
            tmp.unlink(missing_ok=True)
            failed.append(f)
            print(f"[{i}/{len(feeds)}] {f} FAILED: {e}", flush=True)
    return failed


# ---------------------------------------------------------------- feed tables
@dataclass
class Feed:
    key: str
    path: Path
    route_ids: set[str]
    short_to_id: dict[str, str]
    stops_xy: dict[str, tuple[float, float]]
    shapes: dict[str, tuple[np.ndarray, np.ndarray]]      # shape_id -> (xy points, cumulative metres)
    shape_patterns: pl.DataFrame  # route_id, direction_id, shape_id, stops (list[str]), n_trips

    def gtfs_route(self, arrival_route: str) -> str | None:
        """'01' -> '1'; Silver Line / CT routes use the short name ('SL1' -> '741')."""
        if (r := arrival_route.rstrip("_").lstrip("0")) in self.route_ids:   # '746_' -> '746' (Silver Line Way)
            return r
        return self.short_to_id.get(arrival_route)


@lru_cache(maxsize=None)
def feed_stop_ids(feed: str) -> frozenset[str]:
    z = zipfile.ZipFile(feed_path(feed))
    return frozenset(pl.read_csv(io.BytesIO(z.read("stops.txt")), columns=["stop_id"], infer_schema=False)["stop_id"])


@lru_cache(maxsize=2)
def load_feed(feed: str) -> Feed:
    path = feed_path(feed)
    z = zipfile.ZipFile(path)
    read = lambda name, cols: pl.read_csv(io.BytesIO(z.read(name)), columns=cols, infer_schema=False)

    routes = read("routes.txt", ["route_id", "route_short_name", "route_type"])
    stops = read("stops.txt", ["stop_id", "stop_lat", "stop_lon"]).drop_nulls()
    bus = routes.filter(pl.col("route_type") == "3")["route_id"]                     # shapes of bus routes only
    trips = (read("trips.txt", ["route_id", "direction_id", "trip_id", "shape_id"]).drop_nulls("shape_id")
                 .filter(pl.col("route_id").is_in(bus.implode())))
    stop_times = read("stop_times.txt", ["trip_id", "stop_id", "stop_sequence"])
    shapes = read("shapes.txt", ["shape_id", "shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"])

    seqs = (stop_times.with_columns(pl.col("stop_sequence").cast(pl.Int32)).sort("trip_id", "stop_sequence")
                      .group_by("trip_id", maintain_order=True).agg(stops=pl.col("stop_id")))
    shape_patterns = (trips.join(seqs, on="trip_id")
                           .with_columns(key=pl.col("stops").list.join(">"))
                           .group_by("route_id", "direction_id", "shape_id", "key")
                           .agg(pl.col("stops").first(), n_trips=pl.len())
                           .drop("key")
                           .with_columns(pl.col("direction_id").cast(pl.Int8))
                           .sort("n_trips", descending=True))

    shp = {}
    used = set(shape_patterns["shape_id"])
    for (sid,), g in (shapes.filter(pl.col("shape_id").is_in(used))
                            .with_columns(pl.col("shape_pt_sequence").cast(pl.Int32),
                                          pl.col("shape_pt_lat", "shape_pt_lon").cast(pl.Float64))
                            .sort("shape_id", "shape_pt_sequence").group_by("shape_id", maintain_order=True)):
        xy = to_xy(g["shape_pt_lat"].to_numpy(), g["shape_pt_lon"].to_numpy())
        if len(xy) >= 2:
            step = np.hypot(*np.diff(xy, axis=0).T)
            shp[sid] = (xy, np.concatenate([[0.0], np.cumsum(step)]))

    return Feed(key=feed, path=path,
                route_ids=set(routes["route_id"]),
                short_to_id=dict(zip(routes["route_short_name"].fill_null(""), routes["route_id"])),
                stops_xy={s: (float(a), float(o)) for s, a, o in stops.iter_rows()},
                shapes=shp, shape_patterns=shape_patterns)


# ---------------------------------------------------------------- geometry
def project_in_order(shape_xy: np.ndarray, cum: np.ndarray, stops_xy: np.ndarray,
                     max_offset: float = MAX_OFFSET_M) -> tuple[np.ndarray, np.ndarray] | None:
    """Positions along the shape (metres) of stops visited in the given order, or None if impossible.

    For each stop, candidate positions are local minima of its distance to the shape that lie within
    `max_offset`. Dynamic programming picks one candidate per stop, non-decreasing along the shape, with the
    smallest total offset. Returns (along, offset) arrays."""
    a, ab = shape_xy[:-1], np.diff(shape_xy, axis=0)
    seg_len2 = np.maximum((ab ** 2).sum(1), 1e-9)
    ap = stops_xy[:, None, :] - a[None]
    t = np.clip((ap * ab[None]).sum(-1) / seg_len2[None], 0, 1)                    # (stops, segments)
    off = np.hypot(*(ap - t[..., None] * ab[None]).transpose(2, 0, 1))
    along = cum[:-1][None] + t * np.sqrt(seg_len2)[None]

    cands = []
    for i in range(len(stops_xy)):
        o = off[i]
        left = np.concatenate([[np.inf], o[:-1]])
        right = np.concatenate([o[1:], [np.inf]])
        idx = np.flatnonzero((o <= max_offset) & (o <= left) & (o <= right))
        if idx.size == 0:
            return None
        idx = idx[np.argsort(o[idx])[:MAX_CANDIDATES]]
        cands.append((along[i, idx], o[idx]))

    cost, back = cands[0][1].copy(), []
    for i in range(1, len(cands)):
        pa, ca = cands[i - 1][0], cands[i][0]
        ok = ca[:, None] >= pa[None, :] - BACKTRACK_TOL_M                         # (current, previous)
        total = np.where(ok, cost[None, :], np.inf)
        best = total.argmin(1)
        cost = total[np.arange(len(ca)), best] + cands[i][1]
        back.append(best)
    if not np.isfinite(cost.min()):
        return None
    k = int(cost.argmin())
    pick = [k]
    for b in reversed(back):
        k = int(b[k]); pick.append(k)
    pick.reverse()
    return (np.array([cands[i][0][j] for i, j in enumerate(pick)]),
            np.array([cands[i][1][j] for i, j in enumerate(pick)]))


def _is_subsequence(sub: list[str], seq: list[str]) -> list[int] | None:
    """Indices of `sub` inside `seq` (in order), or None."""
    pos, j = [], 0
    for s in sub:
        while j < len(seq) and seq[j] != s:
            j += 1
        if j == len(seq):
            return None
        pos.append(j); j += 1
    return pos


def pattern_distances(feed: Feed, route_id: str, direction_id: int, stops: list[str]) -> dict:
    """Distances between consecutive timepoints of one trip pattern. Returns a dict with keys
    gtfs_route_id, shape_id, method, dist_m (list), n_stops_between (list), max_offset_m, status.

    Shapes are tried in this order (the first that fits the whole pattern wins):
      stop_sequence             own route+direction, trips serve these stops in this order
      stop_sequence_other_route any bus route whose trips serve these stops in order (MBTA files some combined
                                routes under one id, e.g. 62/76 via Hanscom = GTFS 627 appears as route 62)
      geometric                 own route+direction, all stops within MAX_OFFSET_M in order
      pairwise                  each segment on its own; segments that fit no shape get no distance"""
    out = {"gtfs_route_id": None, "shape_id": None, "method": None, "dist_m": None,
           "n_stops_between": None, "max_offset_m": None, "status": "ok"}
    groute = feed.gtfs_route(route_id)
    out["gtfs_route_id"] = groute
    if any(s not in feed.stops_xy for s in stops):
        out["status"] = "stop_not_in_feed"; return out
    sxy = to_xy(np.array([feed.stops_xy[s][0] for s in stops]), np.array([feed.stops_xy[s][1] for s in stops]))
    sp = feed.shape_patterns
    own = sp.filter((pl.col("route_id") == groute) & (pl.col("direction_id") == direction_id)) if groute else sp.clear()
    other = sp.filter(pl.col("route_id") != (groute or ""))
    k = len(stops) - 1

    def by_sequence(cands, sub, xy_sub):
        for row in cands.iter_rows(named=True):
            pos = _is_subsequence(sub, row["stops"])
            if pos is not None and row["shape_id"] in feed.shapes:
                r = project_in_order(*feed.shapes[row["shape_id"]], xy_sub)
                if r is not None:
                    return row["shape_id"], r, (np.diff(pos) - 1).tolist()
        return None

    own_shapes = [s for s in own.group_by("shape_id").agg(pl.col("n_trips").sum())
                                .sort("n_trips", descending=True)["shape_id"] if s in feed.shapes]

    def by_geometry(xy_sub):
        for sid in own_shapes:
            r = project_in_order(*feed.shapes[sid], xy_sub)
            if r is not None:
                return sid, r, [None] * (len(xy_sub) - 1)
        return None

    for method, find in [("stop_sequence", lambda: by_sequence(own, stops, sxy)),
                         ("stop_sequence_other_route", lambda: by_sequence(other, stops, sxy)),
                         ("geometric", lambda: by_geometry(sxy))]:
        if (hit := find()) is not None:
            sid, r, nsb = hit
            out.update(shape_id=sid, method=method, dist_m=np.diff(r[0]).tolist(), n_stops_between=nsb,
                       max_offset_m=float(r[1].max()))
            return out

    dist, nsb, offs, used = [], [], [], []
    for i in range(k):
        pair, xy2 = stops[i:i + 2], sxy[i:i + 2]
        hit = by_sequence(own, pair, xy2) or by_sequence(other, pair, xy2) or by_geometry(xy2)
        dist.append(float(hit[1][0][1] - hit[1][0][0]) if hit else None)
        nsb.append(hit[2][0] if hit else None)
        if hit:
            offs.append(float(hit[1][1].max())); used.append(hit[0])
    if not used:
        out["status"] = "route_not_in_feed" if groute is None else "stops_not_on_any_shape"; return out
    out.update(shape_id=max(set(used), key=used.count), method="pairwise", dist_m=dist, n_stops_between=nsb,
               max_offset_m=max(offs), status="partial" if None in dist else "ok")
    return out


# ---------------------------------------------------------------- cache per feed
CACHE_VERSION = 3  # bump when the distance logic changes, so stale caches are not reused
PATTERN_DIR = INTERIM / "ai1_phase1_1" / f"pattern_distances_v{CACHE_VERSION}"
PATTERN_SCHEMA = {"feed": pl.String, "route_id": pl.String, "direction_id": pl.Int8, "pattern": pl.String,
                  "gtfs_route_id": pl.String, "shape_id": pl.String, "method": pl.String, "status": pl.String,
                  "max_offset_m": pl.Float64, "dist_m": pl.List(pl.Float64), "n_stops_between": pl.List(pl.Int32)}


def distances_for_feed(feed_key: str, patterns: pl.DataFrame) -> pl.DataFrame:
    """Pattern distances for `patterns` (route_id, direction_id, pattern) under one feed, using and extending a
    per-feed Parquet cache, so each feed is opened at most once per pattern."""
    PATTERN_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = PATTERN_DIR / f"{feed_key}.parquet"
    cache = pl.read_parquet(cache_p) if cache_p.exists() else pl.DataFrame(schema=PATTERN_SCHEMA)
    keys = ["route_id", "direction_id", "pattern"]
    todo = patterns.select(keys).unique().join(cache.select(keys), on=keys, how="anti")
    if todo.height:
        feed = load_feed(feed_key)
        rows = []
        for r, d, p in todo.iter_rows():
            res = pattern_distances(feed, r, d, p.split(">"))
            rows.append({"feed": feed_key, "route_id": r, "direction_id": d, "pattern": p, **res})
        cache = pl.concat([cache, pl.DataFrame(rows, schema=PATTERN_SCHEMA)])
        tmp = cache_p.with_suffix(".tmp")
        cache.write_parquet(tmp); tmp.replace(cache_p)
    return cache.join(patterns.select(keys).unique(), on=keys)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Download MBTA GTFS archive feeds (one per rating first, then all).")
    ap.add_argument("what", choices=["download"])
    ap.add_argument("--ratings-only", action="store_true", help="only the 17 rating feeds")
    a = ap.parse_args()
    order = rating_feeds() + ([] if a.ratings_only else feed_index()["feed"].to_list())
    todo = list(dict.fromkeys(order))
    failed = download(todo)
    print(f"{len(available_feeds())} feeds on disk; {len(failed)} failed: {failed}")
