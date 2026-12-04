"""AI 1 Phase 1.2, "Road" group: what kind of road each timepoint segment runs on, from OpenStreetMap.

    python -m src.ai1.osm_features --sample      # segment ids of the 5-route sample
    python -m src.ai1.osm_features               # all segment ids

Steps
1. Stream the Massachusetts extract (data/raw/osm/massachusetts-*.osm.pbf, Geofabrik) once with pyosmium and keep
   only drivable roads and busways inside the MBTA area, and traffic-signal / crossing / stop-sign nodes
   (data/interim/ai1_phase1_2/osm_roads.parquet, osm_nodes.parquet).
2. For each segment id, take its most-used geometry (the GTFS shape and feed that carried most of its trips), cut the
   shape between the two timepoint stops and sample a point every 10 m.
3. Match each point to the nearest OSM road piece within 20 m; count signal, crossing and stop nodes within 15 m of
   the path.
Features per segment id: share of the length on major roads (trunk / primary), secondary, tertiary and minor roads,
mean lanes, mean speed limit (km/h), one-way share, bus-lane share, signals / crossings / stop signs per km, and the
unmatched share (quality check).

Limitation: the map is today's (OSM is not versioned per date here); bus lanes and signals added during 2022-2025
are attributed to the whole period.
"""
from __future__ import annotations

import argparse
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import osmium
import polars as pl
from scipy.spatial import cKDTree

from src.ai1 import gtfs
from src.common.provenance import INTERIM, RAW, write_parquet

OSM_DIR = RAW / "osm"
WORK = INTERIM / "ai1_phase1_2"
BBOX = (-71.65, 42.05, -70.75, 42.75)          # lon_min, lat_min, lon_max, lat_max: the MBTA bus area
DRIVABLE = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "service",
            "living_street", "busway", "bus_guideway", "motorway_link", "trunk_link", "primary_link", "secondary_link",
            "tertiary_link", "road"}
ROAD_CLASS = {"motorway": "major", "trunk": "major", "primary": "major", "motorway_link": "major", "trunk_link": "major",
              "primary_link": "major", "secondary": "secondary", "secondary_link": "secondary", "tertiary": "tertiary",
              "tertiary_link": "tertiary", "busway": "busway", "bus_guideway": "busway"}
STEP_M, MATCH_M, NODE_M = 10.0, 20.0, 15.0


def pbf() -> Path:
    return sorted(OSM_DIR.glob("massachusetts-*.osm.pbf"))[-1]


def _speed_kmh(v: str | None) -> float | None:
    if not v:
        return None
    m = re.match(r"\s*(\d+(?:\.\d+)?)\s*(mph)?", v)
    return None if not m else float(m.group(1)) * (1.609 if m.group(2) else 1.0)


def _lanes(v: str | None) -> float | None:
    try:
        return float(v.split(";")[0]) if v else None
    except ValueError:
        return None


# ---------------------------------------------------------------- 1. extract
def extract() -> tuple[Path, Path]:
    """Roads (one row per consecutive node pair) and point features inside BBOX, streamed from the PBF."""
    roads_p, nodes_p = WORK / "osm_roads.parquet", WORK / "osm_nodes.parquet"
    if roads_p.exists() and nodes_p.exists() and roads_p.stat().st_mtime > pbf().stat().st_mtime:
        return roads_p, nodes_p
    lo0, la0, lo1, la1 = BBOX
    inside = lambda lon, lat: lo0 <= lon <= lo1 and la0 <= lat <= la1
    segs, nodes = {k: [] for k in ("way", "lon0", "lat0", "lon1", "lat1", "cls", "lanes", "speed", "oneway", "bus")}, []
    fp = osmium.FileProcessor(str(pbf())).with_locations().with_filter(osmium.filter.KeyFilter("highway"))
    for obj in fp:
        if obj.is_node():
            h = obj.tags.get("highway")
            if h in ("traffic_signals", "crossing", "stop") and obj.location.valid() and inside(obj.location.lon, obj.location.lat):
                nodes.append((obj.location.lon, obj.location.lat, h))
        elif obj.is_way():
            h = obj.tags.get("highway")
            if h not in DRIVABLE:
                continue
            pts = [(n.lon, n.lat) for n in obj.nodes if n.location.valid()]
            if len(pts) < 2 or not any(inside(*p) for p in pts):
                continue
            t = obj.tags
            bus = h in ("busway", "bus_guideway") or any(k in t for k in ("bus:lanes", "lanes:bus", "busway",
                                                                         "bus:lanes:forward", "bus:lanes:backward"))
            meta = (ROAD_CLASS.get(h, "minor"), _lanes(t.get("lanes")), _speed_kmh(t.get("maxspeed")),
                    t.get("oneway") in ("yes", "1", "true") or h in ("motorway",), bus)
            for (a, b), (c, d) in zip(pts[:-1], pts[1:]):
                for k, v in zip(segs, (obj.id, a, b, c, d, *meta)):
                    segs[k].append(v)
    WORK.mkdir(parents=True, exist_ok=True)
    write_parquet(pl.DataFrame(segs, schema_overrides={"lanes": pl.Float32, "speed": pl.Float32}), roads_p, [pbf()])
    write_parquet(pl.DataFrame(nodes, schema=["lon", "lat", "kind"], orient="row"), nodes_p, [pbf()])
    return roads_p, nodes_p


# ---------------------------------------------------------------- 2. segment geometries
def representative_geometries(name: str) -> pl.DataFrame:
    """Candidate geometries per segment id (feed, shape_id, from_stop, to_stop), most-used first."""
    s = pl.scan_parquet(INTERIM / "ai1_phase1_1" / name / "month=*" / "segments.parquet")
    return (s.group_by("segment_id", "gtfs_route_id", "direction_id", "feed", "shape_id", "from_stop", "to_stop")
             .agg(n=pl.len()).collect(engine="streaming").sort("segment_id", "n", descending=[False, True]))


def _cut(xy: np.ndarray, cum: np.ndarray, a: float, b: float, step: float = STEP_M) -> np.ndarray:
    """Points every `step` metres along the shape between positions a and b."""
    pos = np.arange(a, b, step) if b - a > step else np.array([a, b])
    return np.column_stack([np.interp(pos, cum, xy[:, 0]), np.interp(pos, cum, xy[:, 1])])


def _try(f, shape: str, a: str, b: str, rid: str, did: int, any_shape: bool = False) -> np.ndarray | None:
    """Path between stops a and b on `shape`, else on another shape of the same route and direction in feed f, else
    (any_shape) on any shape of the feed passing both stops within 20 m (detours on other routes' roads)."""
    if a not in f.stops_xy or b not in f.stops_xy:
        return None
    st = gtfs.to_xy(np.array([f.stops_xy[a][0], f.stops_xy[b][0]]), np.array([f.stops_xy[a][1], f.stops_xy[b][1]]))
    same = f.shape_patterns.filter((pl.col("route_id") == rid) & (pl.col("direction_id") == did))["shape_id"].to_list()
    for sh in dict.fromkeys([shape, *same]):
        if sh in f.shapes and (r := gtfs.project_in_order(*f.shapes[sh], st)) is not None:
            return _cut(*f.shapes[sh], r[0][0], r[0][1])
    if any_shape:
        fits = [(r[0][1] - r[0][0], sh, r) for sh, (xy, cum) in f.shapes.items()
                if (r := gtfs.project_in_order(xy, cum, st, max_offset=20.0)) is not None]
        if fits:
            _, sh, r = min(fits, key=lambda x: x[0])
            return _cut(*f.shapes[sh], r[0][0], r[0][1])
    return None


def path_points(geo: pl.DataFrame) -> dict[str, np.ndarray]:
    """Sampled path per segment id. Round k uses each unresolved segment's k-th most-used geometry; within a round
    segments are grouped by feed, so every feed is loaded once per round (feeds are slow to load)."""
    cand = geo.with_columns(rank=pl.int_range(pl.len()).over("segment_id")).filter(pl.col("rank") < 5)
    out: dict[str, np.ndarray] = {}
    for k in range(5):
        todo = cand.filter((pl.col("rank") == k) & ~pl.col("segment_id").is_in(list(out)))
        last = k == 4 or cand.filter(pl.col("rank") == k + 1).height == 0
        for (feed,), rows in todo.group_by("feed"):
            f = gtfs.load_feed(feed)
            for sid, shape, a, b, rid, did in rows.select("segment_id", "shape_id", "from_stop", "to_stop",
                                                          "gtfs_route_id", "direction_id").iter_rows():
                if (pts := _try(f, shape, a, b, rid, did)) is not None:
                    out[sid] = pts
        if last:
            break
    # still unresolved: detours along other routes' roads, on the most-used geometry's feed
    rest = cand.filter((pl.col("rank") == 0) & ~pl.col("segment_id").is_in(list(out)))
    for (feed,), rows in rest.group_by("feed"):
        f = gtfs.load_feed(feed)
        for sid, shape, a, b, rid, did in rows.select("segment_id", "shape_id", "from_stop", "to_stop",
                                                      "gtfs_route_id", "direction_id").iter_rows():
            if (pts := _try(f, shape, a, b, rid, did, any_shape=True)) is not None:
                out[sid] = pts
    return out


# ---------------------------------------------------------------- 3. match
def road_features(name: str) -> pl.DataFrame:
    roads_p, nodes_p = extract()
    roads = pl.read_parquet(roads_p)
    a = gtfs.to_xy(roads["lat0"].to_numpy(), roads["lon0"].to_numpy())
    b = gtfs.to_xy(roads["lat1"].to_numpy(), roads["lon1"].to_numpy())
    tree = cKDTree((a + b) / 2)
    half = np.hypot(*(b - a).T).max() / 2                       # longest road piece: widen the search by this
    nd = pl.read_parquet(nodes_p)
    ntree = {k: cKDTree(gtfs.to_xy(g["lat"].to_numpy(), g["lon"].to_numpy()))
             for (k,), g in nd.group_by("kind")}
    cls = roads["cls"].to_numpy(); lanes = roads["lanes"].to_numpy(); speed = roads["speed"].to_numpy()
    oneway = roads["oneway"].to_numpy(); bus = roads["bus"].to_numpy()
    geo = representative_geometries(name)
    rows = []
    for sid, pts in path_points(geo).items():
        cand = tree.query_ball_point(pts, MATCH_M + min(half, 200.0))
        best = np.full(len(pts), -1); bestd = np.full(len(pts), np.inf)
        for i, (p, cs) in enumerate(zip(pts, cand)):
            if not cs:
                continue
            cs = np.asarray(cs); ab = b[cs] - a[cs]
            t = np.clip(((p - a[cs]) * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-9), 0, 1)
            d = np.hypot(*(p - (a[cs] + t[:, None] * ab)).T)
            j = d.argmin()
            if d[j] <= MATCH_M:
                best[i], bestd[i] = cs[j], d[j]
        m = best >= 0
        km = max(len(pts) - 1, 1) * STEP_M / 1000
        near = lambda k: len(set().union(*ntree[k].query_ball_point(pts, NODE_M))) if k in ntree else 0
        c = cls[best[m]] if m.any() else np.array([])
        share = lambda v: float((c == v).mean()) if m.any() else None
        mean_of = lambda arr: float(np.nanmean(arr[best[m]])) if m.any() and np.isfinite(arr[best[m]]).any() else None
        rows.append({"segment_id": sid, "road_unmatched": float(1 - m.mean()),
                     "road_major": share("major"), "road_secondary": share("secondary"), "road_tertiary": share("tertiary"),
                     "road_minor": share("minor"), "road_busway": share("busway"),
                     "road_bus_lane": float(bus[best[m]].mean()) if m.any() else None,
                     "road_oneway": float(oneway[best[m]].mean()) if m.any() else None,
                     "road_lanes": mean_of(lanes), "road_speed_kmh": mean_of(speed),
                     "signals_per_km": near("traffic_signals") / km, "crossings_per_km": near("crossing") / km,
                     "stop_signs_per_km": near("stop") / km})
    out = pl.DataFrame(rows).with_columns(pl.exclude("segment_id").cast(pl.Float32))
    write_parquet(out, WORK / name / "road_features.parquet", [pbf()], extra={"source_table": f"ai1_phase1_1/{name}"})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--name")
    x = ap.parse_args()
    r = road_features(x.name or ("segments_sample5" if x.sample else "segments"))
    print(r.describe())
