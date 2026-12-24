import datetime as dt

import polars as pl
import pytest

from src.ai3 import pilot as p


def calendar(service, days, start, end):
    return {"service_id": service, "start_date": start, "end_date": end, **{d: x for d, x in zip(p.DOW, days)}}


def test_fiscal_year_ends_on_the_given_day():
    y = p.fiscal_year(dt.date(2025, 6, 30))
    assert (y[0], y[-1], len(y)) == (dt.date(2024, 7, 1), dt.date(2025, 6, 30), 365)
    y = p.fiscal_year(dt.date(2025, 12, 31))
    assert (y[0], len(y)) == (dt.date(2025, 1, 1), 365)


def test_holidays_2025():
    assert p.holidays(2025) == {dt.date(2025, 1, 1), dt.date(2025, 5, 26), dt.date(2025, 7, 4), dt.date(2025, 9, 1),
                                dt.date(2025, 11, 27), dt.date(2025, 12, 25)}


def test_uncovered_days_follow_the_same_weekday():
    # Four weeks of timetable, no exceptions, no Sunday service.
    cal = pl.DataFrame([calendar("wk", "1111100", "20250303", "20250330"), calendar("sat", "0000010", "20250303", "20250330")])
    exc = pl.DataFrame(schema={"service_id": pl.String, "date": pl.String, "exception_type": pl.String})
    # Sundays have no service, which must count as zero and not as a missing weekday.
    active = p.services_by_day(cal, exc)
    active[dt.date(2025, 3, 31)] = {"wk"}
    year = p.fiscal_year(dt.date(2025, 6, 30))
    days = p.service_days(active, year)
    weekdays = sum(d.weekday() < 5 for d in year)
    holidays = 6   # all six fall on weekdays in this year and take Sunday service, which is none
    assert days["wk"] == pytest.approx(weekdays - holidays)
    assert days["sat"] == pytest.approx(sum(d.weekday() == 5 for d in year))


def test_exceptions_are_applied():
    cal = pl.DataFrame([calendar("a", "1111111", "20250303", "20250316")])
    exc = pl.DataFrame({"service_id": ["a", "b"], "date": ["20250305", "20250305"], "exception_type": ["2", "1"]})
    active = p.services_by_day(cal, exc)
    assert active[dt.date(2025, 3, 5)] == {"b"} and active[dt.date(2025, 3, 6)] == {"a"}


def test_fleet_shares_and_newest_model_year():
    inv = pl.DataFrame({"manufacture_year": [2011.0, 2022.0, 2024.0, None], "active_fleet": [2.0, 1.0, 1.0, 5.0]})
    f = p.fleet(inv)
    assert f["model_year"].to_list() == [2011, 2020] and f["share"].to_list() == [0.5, 0.5]


def test_spec_agencies_have_fuel_and_capture():
    assert len(p.SPEC["agencies"]) == 5
    assert all(a["fuel"] in ("D", "CNG") and len(a["capture"]) == 14 for a in p.SPEC["agencies"].values())


def test_a_long_empty_stretch_is_not_a_timetable():
    # The calendar stays open for 26 weeks, but everything after week 10 is cancelled and service returns in week 25.
    start = dt.date(2025, 1, 6)
    cal = pl.DataFrame([calendar("a", "1111111", "20250106", "20250706")])
    off = [start + dt.timedelta(i) for i in range(70, 168)]
    exc = pl.DataFrame({"service_id": ["a"] * len(off), "date": [d.strftime("%Y%m%d") for d in off], "exception_type": ["2"] * len(off)})
    active = p.services_by_day(cal, exc)
    assert not set(off) & set(p.covered(active))
    assert p.service_days(active, p.fiscal_year(dt.date(2025, 6, 30)))["a"] == pytest.approx(365)


def test_a_short_shutdown_stays_a_shutdown():
    cal = pl.DataFrame([calendar("a", "1111111", "20250106", "20250706")])
    off = [dt.date(2025, 2, 3) + dt.timedelta(i) for i in range(7)]
    exc = pl.DataFrame({"service_id": ["a"] * 7, "date": [d.strftime("%Y%m%d") for d in off], "exception_type": ["2"] * 7})
    active = p.covered(p.services_by_day(cal, exc))
    assert all(active[d] == set() for d in off)


def test_a_service_without_trips_does_not_hide_the_end():
    # Weekday buses stop after week 10; a Sunday service without trips stays in the calendar.
    cal = pl.DataFrame([calendar("wk", "1111110", "20250106", "20250316"), calendar("empty", "0000001", "20250106", "20250706")])
    exc = pl.DataFrame(schema={"service_id": pl.String, "date": pl.String, "exception_type": pl.String})
    active = p.services_by_day(cal, exc)
    assert max(p.covered(active)) == dt.date(2025, 7, 6)
    assert max(p.covered(p.only(active, {"wk"}))) == dt.date(2025, 3, 15)
