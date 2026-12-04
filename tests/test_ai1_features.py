from datetime import date

import polars as pl

from src.ai1 import calendar_features, features, osm_features


def test_recent_window_excludes_the_rows_own_day():
    # one segment, three days: the feature on day 3 must use days 1-2 only, never day 3 itself
    d = pl.DataFrame({"segment_id": ["s"] * 3, "day_type": ["Weekday"] * 3, "hour": [8] * 3,
                      "service_date": [date(2025, 3, 10), date(2025, 3, 11), date(2025, 3, 12)],
                      "act": [100, 200, 9999], "sched": [100, 100, 100], "n": [1, 1, 1]})
    r = features._rolling(d, ["segment_id", "day_type", "hour"], "28d", "r", mean_act=True).sort("service_date")
    assert r["r_act"].to_list() == [None, 100.0, 150.0]       # day 1: no history; day 3: mean of 100 and 200
    assert r["r_n"].to_list() == [0, 1, 2]


def test_recent_window_drops_days_older_than_the_period():
    d = pl.DataFrame({"g": [1, 1, 1], "service_date": [date(2025, 1, 1), date(2025, 1, 25), date(2025, 1, 30)],
                      "act": [500, 100, 0], "sched": [100, 100, 100], "n": [1, 1, 1]})
    r = features._rolling(d, ["g"], "7d", "r").sort("service_date")
    assert r["r_ratio"].to_list() == [None, None, 1.0]       # 30 Jan sees only 25 Jan (within 7 days), not 1 Jan


def test_calendar_marathon_school_and_vacation():
    c = calendar_features.calendar_table(date(2024, 4, 12), date(2024, 4, 22))
    row = {r["service_date"]: r for r in c.iter_rows(named=True)}
    assert row[date(2024, 4, 15)]["marathon_day"] and row[date(2024, 4, 15)]["is_holiday"]
    assert row[date(2024, 4, 17)]["school_vacation"] and not row[date(2024, 4, 17)]["school_day"]   # April vacation
    assert row[date(2024, 4, 12)]["school_day"] and row[date(2024, 4, 22)]["school_day"]
    assert not row[date(2024, 4, 13)]["school_day"]                                                  # Saturday


def test_osm_tag_parsing():
    assert osm_features._speed_kmh("25 mph") == 25 * 1.609
    assert osm_features._speed_kmh("50") == 50.0
    assert osm_features._speed_kmh("signals") is None
    assert osm_features._lanes("2;3") == 2.0 and osm_features._lanes("x") is None
