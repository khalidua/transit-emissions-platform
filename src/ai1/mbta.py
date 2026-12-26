"""Reading the MBTA Bus Arrival Departure Times files (one CSV per month)."""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import polars as pl

from src.common.provenance import RAW

ARRIVALS_DIR = RAW / "MBTA_arrival_depature_times"
FILE_RE = re.compile(r"MBTA-Bus-Arrival-Departure-Times_(\d{4}-\d{2})\.csv$")
COLUMNS = ["service_date", "route_id", "direction_id", "half_trip_id", "stop_id", "time_point_id",
           "time_point_order", "point_type", "scheduled", "actual"]
DIRECTION = {"Outbound": 0, "Inbound": 1}  # = GTFS direction_id (Phase 1.0, check 3)
TRIP = ["service_date", "half_trip_id"]
# In MBTA's files for June to December 2024 every scheduled and actual time is 5 hours ahead of Boston time, also after the
# November clock change (checked against the GTFS timetables: 95.5% of departures match after the shift, 2% before).
CLOCK_AHEAD_S = 5 * 3600
CLOCK_AHEAD_FROM, CLOCK_AHEAD_TO = date(2024, 6, 1), date(2024, 12, 31)
FULL_DAY_ROWS = 1000          # smaller days (test files, single routes) are not checked
FIRST_BUS_H = (3.0, 8.0)      # the 0.5% earliest departure of a full service day lies in this range (2022-2025: 4.9 to 5.9)


def month_files(root: Path = ARRIVALS_DIR) -> dict[str, Path]:
    files = {m.group(1): f for f in root.rglob("*.csv") if (m := FILE_RE.search(f.name))}
    return dict(sorted(files.items()))


def seconds_into_service_day(col: str) -> pl.Expr:
    """'1900-01-01 06:05:00.000' (2022) or '1900-01-01T06:05:00Z' (2023+) -> seconds after midnight of the
    service date. Times after midnight are stored on 1900-01-02, so they come out as >= 86,400.
    The 'Z' is misleading: the times are local Boston time (Phase 1.0, check 3), except in June to December 2024, see
    correct_clock()."""
    ts = (pl.col(col).str.replace("T", " ").str.replace("Z", "").str.slice(0, 19)
          .str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S", strict=False))
    return (ts - pl.datetime(1900, 1, 1)).dt.total_seconds().cast(pl.Int32)


def correct_clock(d: pl.DataFrame) -> pl.DataFrame:
    """Move the scheduled and actual times of the affected days back to Boston time. Run times do not change."""
    ahead = pl.when(pl.col("service_date").is_between(CLOCK_AHEAD_FROM, CLOCK_AHEAD_TO)).then(CLOCK_AHEAD_S).otherwise(0)
    return d.with_columns((pl.col("sched_s", "act_s") - ahead).cast(pl.Int32))


def check_clock(d: pl.DataFrame) -> None:
    """Stop if the first buses of a service day (all routes) leave at an impossible hour: the file's clock is then wrong."""
    first = d.group_by("service_date").agg(h=pl.col("sched_s").quantile(0.005) / 3600, n=pl.len()).sort("service_date")
    bad = first.filter((pl.col("n") >= FULL_DAY_ROWS) & ~pl.col("h").is_between(*FIRST_BUS_H))
    if bad.height:
        raise ValueError(f"the clock looks shifted on {bad.height} days, first {bad['service_date'][0]}: "
                         f"earliest departures at {bad['h'][0]:.1f} h")


def read_month(path: Path, routes: list[str] | None = None) -> tuple[pl.DataFrame, dict]:
    """One month of timepoint rows, typed and deduplicated. Returns (rows, counts for the cleaning log)."""
    d = pl.read_csv(path, columns=COLUMNS, infer_schema=False, null_values=["NA", ""])
    if routes:
        d = d.filter(pl.col("route_id").is_in(routes))
    log = {"rows_raw": d.height}
    d = d.filter(pl.col("half_trip_id").is_not_null())
    log["rows_no_trip_id"] = log["rows_raw"] - d.height
    d = d.with_columns(
        service_date=pl.col("service_date").str.to_date(),
        half_trip_id=pl.col("half_trip_id").cast(pl.Float64).cast(pl.Int64),
        direction_id=pl.col("direction_id").replace_strict(DIRECTION, return_dtype=pl.Int8),
        time_point_order=pl.col("time_point_order").cast(pl.Int16),
        sched_s=seconds_into_service_day("scheduled"),
        act_s=seconds_into_service_day("actual"),
    )
    bad = d.filter(pl.col("sched_s").is_null() & pl.col("scheduled").is_not_null()).height \
        + d.filter(pl.col("act_s").is_null() & pl.col("actual").is_not_null()).height
    if bad:
        raise ValueError(f"{path.name}: {bad} time strings failed to parse")
    d = correct_clock(d)
    if routes is None:
        check_clock(d)
    n = d.height
    d = (d.drop("scheduled", "actual")
          .unique(subset=TRIP + ["time_point_order"], keep="first", maintain_order=True)
          .sort(TRIP + ["time_point_order"]))
    log["rows_duplicate"] = n - d.height
    # A trip that lists the same stop at the same scheduled time twice (under different time_point_order) has two
    # conflicting actual times; we cannot tell which is right, so the whole trip is dropped. Almost all of these are
    # on 2024-12-09, when MBTA's file lists every timepoint of the day twice (Phase 1.1 report, 5.2).
    n = d.height
    ambiguous = (d.filter(pl.col("sched_s").is_not_null() & (pl.len().over(TRIP + ["stop_id", "sched_s"]) > 1))
                  .select(TRIP).unique())
    d = d.join(ambiguous, on=TRIP, how="anti")
    log["rows_ambiguous_trip"] = n - d.height
    return d, log


# ---------------------------------------------------------------- timepoint renames
ALIASES_CSV = Path(__file__).with_name("timepoint_aliases.csv")


def derive_timepoint_aliases(files: dict[str, Path] | None = None) -> pl.DataFrame:
    """Find timepoints renamed at a stop (e.g. 'dudly' -> 'nubn' when Dudley became Nubian, March 2022).

    A rename is a stop whose timepoint name A stops being used when name B starts (at most one month overlap).
    Keyed on (stop_id, old name): the same old name can survive at other stops ('buchb'). Maps every old name to
    the newest one, which is the name the current GTFS checkpoint_id uses."""
    files = files or month_files()
    u = pl.concat([pl.scan_csv(p, infer_schema=False).select("stop_id", "time_point_id").unique()
                     .with_columns(month=pl.lit(m)).collect() for m, p in files.items()])
    span = u.group_by("stop_id", "time_point_id").agg(first=pl.col("month").min(), last=pl.col("month").max())
    rows = []
    for (stop,), g in span.filter(pl.len().over("stop_id") > 1).group_by("stop_id"):
        g = g.sort("first")
        names, firsts, lasts = g["time_point_id"].to_list(), g["first"].to_list(), g["last"].to_list()
        sequential = all(lasts[i] <= firsts[i + 1] for i in range(len(names) - 1))
        if sequential:
            rows += [(stop, names[i], names[-1], firsts[-1]) for i in range(len(names) - 1)]
    return pl.DataFrame(rows, schema=["stop_id", "old_tp", "new_tp", "new_since"], orient="row").sort("new_tp", "stop_id")


def canonical_timepoints(rows: pl.DataFrame) -> pl.DataFrame:
    """Replace renamed timepoint names with the current one (table: timepoint_aliases.csv)."""
    al = pl.read_csv(ALIASES_CSV, schema_overrides={"stop_id": pl.String})
    return (rows.join(al.select("stop_id", time_point_id="old_tp", new_tp="new_tp"), on=["stop_id", "time_point_id"], how="left")
                .with_columns(time_point_id=pl.coalesce("new_tp", "time_point_id")).drop("new_tp"))


if __name__ == "__main__":
    a = derive_timepoint_aliases()
    a.write_csv(ALIASES_CSV)
    print(a)
