"""Calendar features for AI 1 (Phase 1.2, "Time" group): one row per service date.

Holidays: US federal + Massachusetts (Patriots' Day = Boston Marathon) from the `holidays` package.
School days (Boston Public Schools): `school_calendar.csv` gives each school year's first and last day and winter
break. Rows marked `rule` follow the usual BPS pattern (first day = Thursday after Labor Day, last day around 20 June,
winter break ~24 Dec – 1 Jan); the 2025-26 row is from the official BPS calendar. February and April vacation are
the Massachusetts pattern: the week (Mon–Fri) of Presidents' Day and of Patriots' Day. Correct the CSV when exact
dates are known; the features follow automatically.
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import holidays
import polars as pl

SCHOOL_CSV = Path(__file__).with_name("school_calendar.csv")


def _week_of(d: date) -> set[date]:
    monday = d - timedelta(days=d.weekday())
    return {monday + timedelta(days=i) for i in range(5)}


def calendar_table(start: date = date(2021, 12, 1), end: date = date(2026, 1, 31)) -> pl.DataFrame:
    """service_date -> month, weekday, is_holiday, holiday_name, near_holiday (day before/after a holiday or the
    Friday after Thanksgiving), school_day (BPS in session), school_vacation (weekday in a school vacation week),
    marathon_day, days_to_christmas (season: shopping traffic)."""
    years = range(start.year, end.year + 1)
    hol = holidays.US(subdiv="MA", years=years)
    sc = pl.read_csv(SCHOOL_CSV, try_parse_dates=True)
    vacation = set()
    for d, name in hol.items():
        if name in ("Washington's Birthday", "Patriots' Day"):     # February and April vacation weeks
            vacation |= _week_of(d)
    rows = []
    d = start
    while d <= end:
        name = hol.get(d)
        yr = sc.filter((pl.col("first_day") <= d) & (pl.col("last_day") >= d))
        in_year = yr.height > 0
        in_winter = in_year and yr["winter_break_start"][0] <= d <= yr["winter_break_end"][0]
        vac = d in vacation or in_winter
        thanksgiving = [h for h, n in hol.items() if n == "Thanksgiving Day" and h.year == d.year]
        near = (d - timedelta(days=1) in hol) or (d + timedelta(days=1) in hol) or \
               (bool(thanksgiving) and d == thanksgiving[0] + timedelta(days=1))
        school = in_year and d.weekday() < 5 and name is None and not vac and \
                 not (thanksgiving and d == thanksgiving[0] + timedelta(days=1))
        xmas = date(d.year, 12, 25)
        rows.append((d, d.month, d.isoweekday(), name is not None, name or "", near, school, vac and d.weekday() < 5,
                     name == "Patriots' Day", (xmas - d).days if 0 <= (xmas - d).days <= 31 else -1))
        d += timedelta(days=1)
    return pl.DataFrame(rows, orient="row", schema={
        "service_date": pl.Date, "month": pl.Int8, "weekday": pl.Int8, "is_holiday": pl.Boolean, "holiday_name": pl.String,
        "near_holiday": pl.Boolean, "school_day": pl.Boolean, "school_vacation": pl.Boolean, "marathon_day": pl.Boolean,
        "days_to_christmas": pl.Int8})
