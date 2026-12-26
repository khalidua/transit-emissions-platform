from datetime import date

import polars as pl
import pytest

from src.ai1 import mbta


def _day(day, first_h, n=1000):
    return pl.DataFrame({"service_date": [day] * n, "sched_s": [int(first_h * 3600) + 60 * i for i in range(n)]}).with_columns(
        act_s=pl.col("sched_s") + 60).with_columns(pl.col("sched_s", "act_s").cast(pl.Int32))


@pytest.mark.parametrize("day,shift", [(date(2024, 5, 31), 0), (date(2024, 6, 1), 18000), (date(2024, 11, 4), 18000),
                                       (date(2024, 12, 31), 18000), (date(2025, 1, 1), 0)])
def test_only_the_affected_days_move_and_run_times_stay(day, shift):
    d = _day(day, 10)
    c = mbta.correct_clock(d)
    assert (d["sched_s"] - c["sched_s"]).unique().to_list() == [shift]
    assert (c["act_s"] - c["sched_s"]).equals(d["act_s"] - d["sched_s"])


def test_the_guard_stops_on_a_shifted_day_and_accepts_a_normal_one():
    mbta.check_clock(_day(date(2025, 3, 3), 5))
    with pytest.raises(ValueError, match="clock looks shifted on 1 days"):
        mbta.check_clock(pl.concat([_day(date(2025, 3, 3), 5), _day(date(2025, 3, 4), 10)]))


def test_read_month_returns_boston_time(tmp_path):
    rows = ["service_date,route_id,direction_id,half_trip_id,stop_id,time_point_id,time_point_order,point_type,scheduled,actual"]
    rows += [f"2024-10-0{k},01,Inbound,{t},{s},{p},{o},Midpoint,1900-01-01T10:{m + t:02d}:00Z,1900-01-01T10:{m + t:02d}:30Z"
             for k in (1, 2) for t in range(20) for o, (s, p, m) in enumerate([(110, "hhgat", 5), (67, "maput", 8)], 1)]
    f = tmp_path / "m.csv"
    f.write_text("\n".join(rows))
    d, _ = mbta.read_month(f)
    assert d["sched_s"].min() == 5 * 3600 + 5 * 60 and (d["act_s"] - d["sched_s"]).unique().to_list() == [30]
