"""AI 3 step 1: how many agencies have both reported fuel and a GTFS feed for the same year?

    python -m src.ai3.coverage links     # NTD ID -> candidate GTFS URLs (FTA weblinks, Transitland atlas, Mobility Database)
    python -m src.ai3.coverage live      # does each URL return a zip today?
    python -m src.ai3.coverage wayback   # (repeat until nothing is left) which months does the Wayback Machine hold a copy of each URL?
    python -m src.ai3.coverage report    # agencies with fuel + feed, per year

`live` and `wayback` cache one line per URL, so an interrupted run continues where it stopped.
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/gtfs_link"
OUT = ROOT / "data/interim/ai3_step1"
PANEL = ROOT / "data/interim/ai2_phase4_1/agency_year_panel.parquet"
YEARS = (2022, 2023, 2024, 2025)
UA = {"User-Agent": "gtfs-coverage-check/1.0"}


def norm(url: str) -> str:
    """Compare URLs without scheme, www, case or trailing slash."""
    return re.sub(r"^https?://(www\.)?", "", url.strip(), flags=re.I).rstrip("/").lower()


def usable() -> pl.DataFrame:
    return pl.read_parquet(PANEL).filter(pl.col("usable") & pl.col("report_year").is_in(YEARS))


def atlas_links() -> list[tuple[str, str, str]]:
    feeds, link = {}, {}
    for f in sorted((RAW / "transitland_atlas_0abf12e").glob("*.json")):
        j = json.loads(f.read_text())
        ops = [(o, None) for o in j.get("operators", [])]
        for fd in j.get("feeds", []):
            feeds[fd["id"]] = fd
            ops += [(o, fd["id"]) for o in fd.get("operators", [])]
        for o, own in ops:
            ids = {a.get("feed_onestop_id") or own for a in o.get("associated_feeds", [])} | {own}
            for x in re.split(r"[,;\s]+", (o.get("tags") or {}).get("us_ntd_id") or ""):
                if x.isdigit():
                    link.setdefault(x.zfill(5), set()).update(i for i in ids if i)
    rows = []
    for ntd, ids in link.items():
        for i in ids:
            fd = feeds.get(i, {})
            if fd.get("spec") != "gtfs":
                continue
            u = fd.get("urls", {})
            rows += [(ntd, x, "atlas") for x in [u.get("static_current")] if x]
            rows += [(ntd, x, "atlas_old") for x in u.get("static_historic", [])]
    return rows


def links() -> None:
    rows = atlas_links()
    for tag in ("2023", "current"):
        d = pl.read_csv(RAW / f"fta_gtfs_weblinks_{tag}.csv", infer_schema_length=0)
        d = d.filter(pl.col("mode").is_in(["MB", "RB"]) & pl.col("weblink").is_not_null())
        rows += [(n, u, f"fta_{tag}") for n, u in d.select("ntd_id", "weblink").unique().iter_rows()]
    t = pl.DataFrame(rows, schema=["ntd_id", "url", "source"], orient="row")
    t = t.filter(pl.col("ntd_id").is_in(usable()["ntd_id"].unique().to_list()) & pl.col("url").str.contains(r"^https?://"))
    t = t.with_columns(pl.col("url").str.split("#").list.first().str.strip_chars().alias("url"))
    t = t.with_columns(pl.col("url").map_elements(norm, return_dtype=pl.String).alias("key"))
    m = pl.read_csv(RAW / "mobilitydb_feeds_v2.csv", infer_schema_length=0).filter(
        (pl.col("data_type") == "gtfs") & pl.col("urls.direct_download").is_not_null())
    m = m.select(pl.col("id").alias("mdb_id"),
                 pl.col("urls.direct_download").map_elements(norm, return_dtype=pl.String).alias("key")).unique("key")
    t = t.join(m, on="key", how="left")
    t.write_csv(OUT / "agency_links.csv")
    print(t.group_by("source").agg(pl.len(), pl.col("ntd_id").n_unique().alias("agencies")).sort("source"))
    print("agencies", t["ntd_id"].n_unique(), "| distinct URLs", t["key"].n_unique(),
          "| agencies with a Mobility Database feed", t.filter(pl.col("mdb_id").is_not_null())["ntd_id"].n_unique())


def fetch(url: str, headers: dict | None = None, size: int | None = None, timeout: int = 30):
    url = urllib.parse.quote(url, safe=":/?&=%#+,;@()!*'~$[]")
    with urllib.request.urlopen(urllib.request.Request(url, headers={**UA, **(headers or {})}), timeout=timeout) as r:
        return r.status, r.read(size) if size else r.read()


def cached(name: str, fn, workers: int) -> None:
    path = OUT / f"{name}.jsonl"
    done = {json.loads(l)["key"] for l in path.read_text().splitlines()} if path.exists() else set()
    t = pl.read_csv(OUT / "agency_links.csv", infer_schema_length=0).unique("key", keep="first", maintain_order=True)
    todo = [(k, u) for k, u in t.select("key", "url").iter_rows() if k not in done]
    print(f"{name}: {len(done)} cached, {len(todo)} to do", flush=True)
    t0, failed = time.time(), 0
    with open(path, "a") as f, ThreadPoolExecutor(workers) as ex:
        for n, fut in enumerate(as_completed([ex.submit(fn, k, u) for k, u in todo]), 1):
            r = fut.result()
            if r.pop("retry", False):   # not cached, so the next run tries it again
                failed += 1
            else:
                f.write(json.dumps(r) + "\n"); f.flush()
            if n % 100 == 0:
                print(f"  {n}/{len(todo)} {time.time() - t0:.0f}s, failed {failed}", flush=True)
    print(f"{name}: finished in {time.time() - t0:.0f}s, failed {failed}", flush=True)


def live_one(key: str, url: str) -> dict:
    try:
        status, b = fetch(url, {"Range": "bytes=0-3"}, size=4, timeout=20)
        return {"key": key, "status": status, "zip": b[:2] == b"PK"}
    except urllib.error.HTTPError as e:
        return {"key": key, "status": e.code, "zip": False}
    except Exception as e:
        return {"key": key, "status": 0, "zip": False, "error": type(e).__name__}


def cdx(timeout: int = 30, **params) -> list | None:
    """One Wayback index query, or None if the service refused it."""
    q = urllib.parse.urlencode({"output": "json", "from": "2021", "to": "2026",
                                "fl": "original,timestamp,statuscode,mimetype,length", **params})
    try:
        _, b = fetch(f"https://web.archive.org/cdx/search/cdx?{q}", timeout=timeout)
        return json.loads(b)[1:] if b.strip() else []
    except urllib.error.HTTPError as e:
        return [] if e.code in (400, 403, 404) else None
    except Exception:
        return None


def captures(rows: list) -> list[str]:
    """Timestamps of real feed files. A revisit is the same content as an earlier capture (no status of its own)."""
    real = [r[1] for r in rows if r[2] == "200" and "html" not in r[3] and int(r[4] if r[4].isdigit() else 0) > 2000]
    return sorted(real + [r[1] for r in rows if "revisit" in r[3]]) if real else []


def wayback(budget: float = 100, pause: float = 1.0) -> None:
    """One request at a time: the archive blocks clients that open many connections.

    Hosts with several of our URLs get one query for the whole host. Older (historic) URLs are only looked up for
    agencies that still miss a year. Stops after `budget` seconds, or when refused; run again to continue.
    """
    path = OUT / "wayback.jsonl"
    done = {r["key"]: r["captures"] for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}
    t = pl.read_csv(OUT / "agency_links.csv", infer_schema_length=0)
    rank = {"fta_current": 0, "fta_2023": 0, "atlas": 1, "atlas_old": 2}
    years = {}
    for n, k in t.select("ntd_id", "key").iter_rows():
        years.setdefault(n, set()).update(c[:4] for c in done.get(k, []))
    need = {str(y) for y in YEARS}
    host = lambda k: k.split("/")[0]
    shared = {h for h, n in t.unique("key")["key"].map_elements(host, return_dtype=pl.String).value_counts().iter_rows()
              if n >= 3 and h not in ("github.com", "drive.google.com", "s3.amazonaws.com", "docs.google.com", "www.dropbox.com")}
    todo = sorted(((rank[s], k, u, n) for n, u, s, k in t.select("ntd_id", "url", "source", "key").iter_rows() if k not in done))
    t0, sent, refused = time.time(), 0, 0
    with open(path, "a") as f:
        def save(k, c):
            done[k] = c
            f.write(json.dumps({"key": k, "captures": c}) + "\n"); f.flush()
            for n in t.filter(pl.col("key") == k)["ntd_id"]:
                years[n].update(x[:4] for x in c)
        for _, k, u, n in todo:
            if time.time() - t0 > budget or refused >= 3:
                break
            if k in done or need <= years[n] or host(k) in ("drive.google.com", "docs.google.com"):
                continue
            h = host(k)
            rows = cdx(url=h, matchType="host", filter="!mimetype:text/html", limit=50000, timeout=20) if h in shared else cdx(url=u)
            sent += 1
            if rows is None and h in shared:   # site too big for one query: look its links up one by one instead
                shared.discard(h)
                rows = cdx(url=u); sent += 1
            if rows is None:
                refused += 1; time.sleep(10); continue
            refused = 0
            if h in shared:
                by = {}
                for r in rows:
                    by.setdefault(norm(r[0]).replace(":80/", "/"), []).append(r)
                for k2 in t.filter(pl.col("key").str.starts_with(h + "/"))["key"].unique():
                    if k2 not in done:
                        save(k2, captures(by.get(k2, [])))
                shared.discard(h)
            else:
                save(k, captures(rows))
            if sent % 25 == 0:
                print(f"  {sent} requests, {len(done)} links done, {time.time() - t0:.0f}s", flush=True)
            time.sleep(pause)
    left = len({k for _, k, _, n in todo if k not in done and not need <= years[n]})
    print(f"wayback: {sent} requests in {time.time() - t0:.0f}s, refused in a row {refused}; {left} URLs still worth checking; "
          f"{sum(need <= v for v in years.values())} agencies have every year", flush=True)


def report() -> None:
    t = pl.read_csv(OUT / "agency_links.csv", infer_schema_length=0)
    load = lambda n: {r["key"]: r for r in map(json.loads, (OUT / f"{n}.jsonl").read_text().splitlines())}
    live, wb = load("live"), load("wayback")
    keys = t["key"].unique().to_list()
    print(f"URLs {len(keys)} | live zip today {sum(live.get(k, {}).get('zip', False) for k in keys)} | "
          f"archived at least once {sum(bool(wb.get(k, {}).get('captures')) for k in keys)} | not checked {sum(k not in wb for k in keys)}")
    caps, now, mdb = {}, set(), set()
    for n, k, m in t.select("ntd_id", "key", "mdb_id").iter_rows():
        caps.setdefault(n, set()).update(c[:8] for c in wb.get(k, {}).get("captures", []))
        if live.get(k, {}).get("zip"): now.add(n)
        if m: mdb.add(n)
    rows, detail, u = [], [], usable()
    for y in YEARS:
        s = u.filter(pl.col("report_year") == y)
        co2 = dict(s.select("ntd_id", "co2_t").iter_rows())
        same = {n for n in co2 if any(c[:4] == str(y) for c in caps.get(n, ()))}
        near = {n for n in co2 if any(f"{y-1}0701" <= c <= f"{y+1}0630" for c in caps.get(n, ()))}
        share = lambda S: round(100 * sum(co2[n] for n in S & co2.keys()) / sum(co2.values()), 1)
        rows.append({"year": y, "fuel": len(co2), "feed_same_year": len(same), "co2_pct_same": share(same),
                     "feed_within_6_months": len(near), "co2_pct_near": share(near),
                     "live_today": len(now & co2.keys()), "in_mobility_db": len(mdb & co2.keys())})
        detail += [{"ntd_id": n, "report_year": y, "same_year": n in same, "within_6_months": n in near,
                    "live_today": n in now, "in_mobility_db": n in mdb} for n in co2]
    r = pl.DataFrame(rows); r.write_csv(OUT / "coverage_by_year.csv")
    d = pl.DataFrame(detail); d.write_csv(OUT / "coverage_agency_year.csv")
    with pl.Config(tbl_cols=-1, tbl_width_chars=200):
        print(r)
    for c in ("same_year", "within_6_months"):
        g = d.filter(pl.col(c)).group_by("ntd_id").len()
        print(f"{c}: {g.height} agencies, {g['len'].sum()} agency-years; years per agency {dict(sorted(g['len'].value_counts().iter_rows()))}")
    big = u.filter(pl.col("report_year") == 2024).join(d.filter(pl.col("report_year") == 2024), on="ntd_id")
    print(big.with_columns(size=pl.when(pl.col("active_buses") <= 50).then(pl.lit("1: 10-50")).when(pl.col("active_buses") <= 250)
          .then(pl.lit("2: 51-250")).otherwise(pl.lit("3: >250"))).group_by("size").agg(pl.len(), pl.col("same_year").sum(), pl.col("within_6_months").sum()).sort("size"))


if __name__ == "__main__":
    {"links": links, "report": report, "live": lambda: cached("live", live_one, 24),
     "wayback": lambda: wayback(float(sys.argv[2]) if len(sys.argv) > 2 else 100)}[sys.argv[1]]()
