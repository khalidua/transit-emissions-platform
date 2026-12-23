"""Checks for the AI 3 step 1 coverage script (no network)."""
import json

import polars as pl

from src.ai3 import coverage as c


def test_norm_ignores_scheme_www_case_and_slash():
    assert c.norm("https://www.Foo.org/GTFS/a.zip/") == c.norm("http://foo.org/gtfs/a.zip")


def test_captures_keep_feeds_only():
    row = lambda ts, st, mime, n: ["http://x/a.zip", ts, st, mime, n]
    zip_, page, tiny = row("20230101", "200", "application/zip", "9000"), row("20230201", "200", "text/html", "9000"), row("20230301", "200", "application/zip", "300")
    revisit, missing = row("20240101", "-", "warc/revisit", "500"), row("20240201", "404", "application/zip", "9000")
    assert c.captures([zip_, page, tiny, revisit, missing]) == ["20230101", "20240101"]
    assert c.captures([page, revisit]) == []      # a repeat of a web page is not a feed


def test_wayback_batches_hosts_and_skips_covered_agencies(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "OUT", tmp_path)
    rows = [("00001", "https://a.org/new.zip", "fta_current"), ("00001", "https://b.org/old.zip", "atlas_old")]
    rows += [(f"0000{i}", f"https://host.org/{i}.zip", "fta_current") for i in (2, 3, 4)]
    pl.DataFrame([(n, u, s, c.norm(u), None) for n, u, s in rows], orient="row",
                 schema={"ntd_id": pl.String, "url": pl.String, "source": pl.String, "key": pl.String, "mdb_id": pl.String}
                 ).write_csv(tmp_path / "agency_links.csv")
    calls = []

    def fake(**p):
        calls.append(p["url"])
        urls = ["http://host.org:80/2.zip"] if p["url"] == "host.org" else ["https://a.org/new.zip"]
        return [[u, f"{y}0601", "200", "application/zip", "9000"] for u in urls for y in c.YEARS]

    monkeypatch.setattr(c, "cdx", fake)
    c.wayback(budget=10, pause=0)
    got = {r["key"]: r["captures"] for r in map(json.loads, (tmp_path / "wayback.jsonl").read_text().splitlines())}
    assert sorted(calls) == ["host.org", "https://a.org/new.zip"]   # one call per host; b.org skipped
    assert len(got["host.org/2.zip"]) == 4 and got["host.org/3.zip"] == []


def test_refused_lookups_are_not_saved_as_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "OUT", tmp_path)
    monkeypatch.setattr(c.time, "sleep", lambda s: None)
    monkeypatch.setattr(c, "cdx", lambda **p: None)
    pl.DataFrame({"ntd_id": ["00001"], "url": ["https://a.org/x.zip"], "source": ["atlas"], "key": ["a.org/x.zip"], "mdb_id": [None]}
                 ).write_csv(tmp_path / "agency_links.csv")
    c.wayback(budget=5, pause=0)
    assert (tmp_path / "wayback.jsonl").read_text() == ""


def test_a_site_too_big_for_one_query_is_looked_up_link_by_link(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "OUT", tmp_path)
    urls = [f"https://big.org/{i}.zip" for i in range(3)]
    pl.DataFrame({"ntd_id": ["00001", "00002", "00003"], "url": urls, "source": ["fta_current"] * 3,
                  "key": [c.norm(u) for u in urls], "mdb_id": [None] * 3}).write_csv(tmp_path / "agency_links.csv")
    calls = []

    def fake(**p):
        calls.append(p["url"])
        return None if p["url"] == "big.org" else []

    monkeypatch.setattr(c, "cdx", fake)
    c.wayback(budget=10, pause=0)
    assert calls == ["big.org", *urls]      # the failing site query is sent once, not once per link
