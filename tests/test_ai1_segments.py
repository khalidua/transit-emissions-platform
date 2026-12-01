from datetime import date

import numpy as np
import polars as pl

from src.ai1 import gtfs, mbta, segments


def _line(points):
    xy = np.array(points, dtype=float)
    return xy, np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])


def test_projection_straight_line():
    xy, cum = _line([(0, 0), (1000, 0)])
    along, off = gtfs.project_in_order(xy, cum, np.array([[100, 10], [600, -20]]))
    assert np.allclose(along, [100, 600]) and np.allclose(off, [10, 20])


def test_projection_loop_route_start_equals_end():
    # square loop 0 -> 400 -> 800 -> 1200 -> 1600 m, back at the start: first and last stop are the same place
    xy, cum = _line([(0, 0), (400, 0), (400, 400), (0, 400), (0, 0)])
    stops = np.array([[0, 5], [400, 200], [0, 5]])
    along, _ = gtfs.project_in_order(xy, cum, stops)
    assert np.allclose(along, [0, 600, 1600], atol=6)


def test_projection_rejects_wrong_order_and_far_stops():
    xy, cum = _line([(0, 0), (1000, 0)])
    assert gtfs.project_in_order(xy, cum, np.array([[600, 0], [100, 0]])) is None   # backwards
    assert gtfs.project_in_order(xy, cum, np.array([[100, 0], [600, 200]])) is None  # 200 m off the shape


def test_subsequence():
    assert gtfs._is_subsequence(["a", "c"], ["a", "b", "c"]) == [0, 2]
    assert gtfs._is_subsequence(["c", "a"], ["a", "b", "c"]) is None


def test_times_after_midnight_and_both_formats():
    d = pl.DataFrame({"t": ["1900-01-01 23:58:00.000", "1900-01-02T00:03:30Z"]})
    s = d.select(mbta.seconds_into_service_day("t"))["t"].to_list()
    assert s == [86280, 86610]          # run time across midnight = 330 s


def test_read_month_drops_trips_with_a_timepoint_listed_twice(tmp_path):
    # trip 1: every timepoint listed twice with conflicting actual times (as on 2024-12-09) -> dropped
    # trip 2: loop route, same stop at start and end but at different scheduled times -> kept
    t = lambda hm: f"1900-01-01T{hm}:00Z"
    rows = [("1", "a", 1, "06:00", "06:00"), ("1", "a", 2, "06:00", "07:30"), ("1", "b", 3, "06:05", "06:06"),
            ("1", "b", 4, "06:05", "06:07"),
            ("2", "a", 1, "07:00", "07:01"), ("2", "b", 2, "07:05", "07:06"), ("2", "a", 3, "07:10", "07:12")]
    csv = tmp_path / "MBTA-Bus-Arrival-Departure-Times_2024-12.csv"
    pl.DataFrame({"service_date": ["2024-12-09"] * len(rows), "route_id": ["01"] * len(rows),
                  "direction_id": ["Inbound"] * len(rows), "half_trip_id": [r[0] for r in rows],
                  "stop_id": [r[1] for r in rows], "time_point_id": [r[1] for r in rows],
                  "time_point_order": [r[2] for r in rows], "point_type": ["Midpoint"] * len(rows),
                  "scheduled": [t(r[3]) for r in rows], "actual": [t(r[4]) for r in rows]}).write_csv(csv)
    d, log = mbta.read_month(csv)
    assert d["half_trip_id"].unique().to_list() == [2] and d.height == 3
    assert log["rows_ambiguous_trip"] == 4


def test_make_segments_pairs_consecutive_timepoints():
    rows = pl.DataFrame({
        "service_date": [date(2024, 3, 13)] * 3, "route_id": ["01"] * 3, "direction_id": [1] * 3,
        "half_trip_id": [7] * 3, "stop_id": ["s1", "s2", "s3"], "time_point_id": ["a", "b", "c"],
        "time_point_order": [1, 2, 3], "point_type": ["Startpoint", "Midpoint", "Endpoint"],
        "sched_s": [86280, 86400, 86580], "act_s": [86290, 86430, None]})
    s = segments.make_segments(rows)
    assert s.height == 2
    assert s["sched_run_s"].to_list() == [120, 180]
    assert s["act_run_s"].to_list() == [140, None]
    assert s["is_first"].to_list() == [True, False] and s["is_last"].to_list() == [False, True]
    assert s["pattern"].unique().to_list() == ["s1>s2>s3"]


def test_assign_feed_covers_every_day():
    dates = pl.Series(pl.date_range(date(2022, 1, 1), date(2025, 12, 31), eager=True))
    feeds = gtfs.assign_feed(dates)
    assert feeds.null_count() == 0
    assert gtfs.assign_feed(pl.Series([date(2024, 3, 13)]))[0] is not None


def test_feed_for_dates_uses_exact_feed_or_nearest_available():
    have = gtfs.available_feeds()
    m = gtfs.feed_for_dates(pl.Series([date(2024, 3, 13), date(2023, 6, 1)]))
    m = dict(zip(m["service_date"].to_list(), zip(m["feed"].to_list(), m["feed_exact"].to_list())))
    assert m[date(2024, 3, 13)] == ("20240313", True)          # downloaded since Phase 1.0
    feed, exact = m[date(2023, 6, 1)]
    assert feed in have and exact == (gtfs.assign_feed(pl.Series([date(2023, 6, 1)]))[0] in have)
