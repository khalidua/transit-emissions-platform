"""Checks for the riders-per-route test on made-up data (no downloads)."""
import datetime as dt
import hashlib
import io
import zipfile

import numpy as np
import polars as pl
import pytest

from src.ai2 import passenger_gate as g


def test_pass_mark_is_unchanged():
    assert hashlib.sha256(g.SPEC.read_bytes()).hexdigest() == g.SPEC_SHA


def test_month_has_the_right_days():
    assert g.day_counts(2025, 4) == {"weekday": 22, "saturday": 4, "sunday": 4}


@pytest.fixture
def feed(tmp_path):
    """One route, weekdays only, timetable starting 14 April 2025: 2 one-hour trips a day. 18 April is cancelled."""
    f = {"routes.txt": "route_id,route_short_name,route_type\nR,7,3\nT,Rail,1\n",
         "calendar.txt": "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\nW,1,1,1,1,1,0,0,20250414,20250601\n",
         "calendar_dates.txt": "service_id,date,exception_type\nW,20250418,2\n",
         "trips.txt": "route_id,service_id,trip_id\nR,W,a\nR,W,b\nT,W,c\n",
         "stops.txt": "stop_id,stop_lat,stop_lon\n1,40.0,-80\n2,40.1,-80\n",
         "stop_times.txt": "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n" + "".join(f"{t},{h}:00:00,{h}:00:00,{s},{s}\n" for t, h0 in (("a", 8), ("b", 24), ("c", 9)) for s, h in ((1, h0), (2, h0 + 1)))}
    with zipfile.ZipFile(tmp_path / "x.zip", "w") as z:
        for k, v in f.items():
            z.writestr(k, v)
    return tmp_path / "x.zip"


def test_service_counts_trips_hours_and_km(feed):
    s, served = g.service(feed, 2025, 4, "route_short_name")
    r = s.row(0, named=True)
    assert s.height == 1 and r["route"] == "7"                       # rail is left out
    assert r["trips"] == pytest.approx(2 * 22)                        # uncovered weekdays filled up to 22
    assert r["hours"] == pytest.approx(2 * 22) and r["km"] == pytest.approx(44 * 11.1195 * g.DETOUR, rel=1e-3)
    assert served.height == 2


def fake(seed=0, bend=0.0):
    rng, parts = np.random.default_rng(seed), []
    for n, (c, scale) in enumerate(zip(g.CITIES, (50, 80, 60, 25, 20, 10))):
        k = 80
        h, tr, ppl = rng.lognormal(6, 1, k), rng.lognormal(6, 0.7, k), rng.lognormal(9, 0.8, k)
        jobs = rng.lognormal(8, 0.8, k)
        lp = np.log(ppl) - 9
        rel = 0.4 * (np.log(tr) - 6) + 0.3 * lp + bend * np.sign(lp) * np.sign(np.log(jobs) - 8) + rng.normal(0, 0.1, k)
        parts.append(pl.DataFrame({"route": [str(i) for i in range(k)], "riders": scale * h * np.exp(rel), "trips": tr, "hours": h, "km": h * rng.uniform(15, 30, k),
                                   "people": ppl, "jobs": jobs, "nocar": ppl / 5, "city": [c] * k}))
    return pl.concat(parts)


def test_test_city_counts_cannot_leak(monkeypatch):
    monkeypatch.setattr(g, "MODELS", g.MODELS[:2])
    d = fake()
    a, _ = g.run_city(d, "Chicago")
    # shuffle Chicago's riders between routes, same total: predictions must not move
    k = d["city"].to_numpy() == "Chicago"
    r = d["riders"].to_numpy().copy()
    r[k] = np.random.default_rng(1).permutation(r[k])
    b, _ = g.run_city(d.with_columns(pl.Series("riders", r)), "Chicago")
    for m in g.METHODS:
        assert np.allclose(a[m], b[m])
        assert a[m].sum() == pytest.approx(a["riders"].sum())


def test_real_nonlinear_effect_is_found_and_none_is_not_invented(monkeypatch):
    monkeypatch.setattr(g, "MODELS", [m for m in g.MODELS if m["num_leaves"] == 8 and m["rounds"] == 300])
    out = {}
    for name, bend in (("bent", 0.5), ("straight", 0.0)):
        d = fake(bend=bend)
        out[name] = g.judge(pl.concat([g.run_city(d, c)[0] for c in g.CITIES]))[1]
    assert out["bent"]["GO"] and not out["straight"]["GO"]


def test_new_york_select_bus_names_match():
    d = pl.DataFrame({"r": ["M15+", "M15-SBS", "bx12+", "B1"]})
    assert d.select(g.same_name("New York", "r"))["r"].to_list() == ["M15+", "M15+", "BX12+", "B1"]
