"""Hourly weather at Boston Logan airport (KBOS) for AI 1 (Phase 1.2, "Weather" group).

    python -m src.ai1.weather          # download missing years, print a summary

Source: the airport's own METAR reports (the NWS/NOAA ASOS station at Logan), as archived by the Iowa Environmental
Mesonet (mesonet.agron.iastate.edu), one CSV per year in data/raw/iem_asos/. NOAA's Global Hourly (ISD) files hold the
same reports but stop at the end of August 2025, inside the test year; on Jan 2022 - Aug 2025 the two agree (Phase 1.2
report). Times in the files are UTC; the table is keyed by local Boston date and hour, the clock time of the bus trip.

Fields: tmpf (°F), p01i (precipitation in the hour before a routine report, inches; a trace is stored as 0.0001),
vsby (visibility, miles), sknt (wind, knots), wxcodes (present weather: RA rain, DZ drizzle, SN snow, PL ice pellets,
FG fog, TS thunder; '+' heavy, '-' light).
"""
from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import polars as pl

from src.common.provenance import RAW

IEM_DIR = RAW / "iem_asos"
YEARS = range(2021, 2026)
URL = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=BOS&data=tmpf&data=p01i&data=vsby&data=sknt"
       "&data=wxcodes&data=snowdepth&year1={y}&month1=1&day1=1&year2={y1}&month2=1&day2=1&tz=Etc/UTC&format=onlycomma"
       "&latlon=no&missing=empty&trace=0.0001&report_type=3&report_type=4")


def files() -> list[Path]:
    return [IEM_DIR / f"BOS_{y}.csv" for y in YEARS]


def download(force: bool = False) -> None:
    IEM_DIR.mkdir(parents=True, exist_ok=True)
    for y, p in zip(YEARS, files()):
        if p.exists() and not force:
            continue
        with urllib.request.urlopen(URL.format(y=y, y1=y + 1), timeout=300) as r:
            tmp = p.with_suffix(".part"); tmp.write_bytes(r.read()); tmp.replace(p)
        print(f"{y}: {p.stat().st_size:,} bytes"); time.sleep(2)   # be polite to the archive


def hourly_table() -> pl.DataFrame:
    """local_date, local_hour -> temp_c, precip_mm (that hour), precip_3h_mm, precip_day_mm (since local midnight,
    up to that hour), heavy_precip, raining, snowing, snow_24h (snow reported in the last 24 h), fog, thunder,
    visibility_km, wind_ms, freezing (temp <= 0 °C)."""
    num = lambda c: pl.col(c).cast(pl.Float64, strict=False)
    d = (pl.concat([pl.read_csv(p, infer_schema=False) for p in files() if p.exists()])
           .with_columns(t=pl.col("valid").str.to_datetime("%Y-%m-%d %H:%M", time_zone="UTC")
                                 .dt.convert_time_zone("America/New_York"),
                         wx=pl.col("wxcodes").fill_null(""))
           .with_columns(local_date=pl.col("t").dt.date(), local_hour=pl.col("t").dt.hour().cast(pl.Int8),
                         routine=pl.col("t").dt.minute() == 54,            # KBOS routine report at :54
                         temp_c=(num("tmpf") - 32) * 5 / 9, p_mm=num("p01i") * 25.4,
                         vis_km=num("vsby") * 1.609, wind_ms=num("sknt") * 0.5144,
                         rain=pl.col("wx").str.contains("RA|DZ"), snow=pl.col("wx").str.contains("SN|SG|PL"),
                         heavy=pl.col("wx").str.contains(r"\+"), fog=pl.col("wx").str.contains("FG"),
                         thunder=pl.col("wx").str.contains("TS")))
    h = d.group_by("local_date", "local_hour").agg(
        temp_c=pl.col("temp_c").mean(),
        precip_mm=pl.col("p_mm").filter(pl.col("routine")).max(),
        raining=pl.col("rain").any(), snowing=pl.col("snow").any(), heavy_precip=pl.col("heavy").any(),
        fog=pl.col("fog").any(), thunder=pl.col("thunder").any(),
        visibility_km=pl.col("vis_km").min(), wind_ms=pl.col("wind_ms").mean())
    grid = (pl.DataFrame({"t": pl.datetime_range(pl.datetime(YEARS[0], 1, 1), pl.datetime(YEARS[-1], 12, 31, 23), "1h",
                                                 eager=True)})
              .select(local_date=pl.col("t").dt.date(), local_hour=pl.col("t").dt.hour().cast(pl.Int8)).unique()
              .sort("local_date", "local_hour"))
    h = grid.join(h, on=["local_date", "local_hour"], how="left").sort("local_date", "local_hour").with_columns(
        pl.col("precip_mm").fill_null(0.0),                                   # no routine report: none measured
        pl.col("temp_c", "visibility_km", "wind_ms").interpolate().fill_null(strategy="forward", limit=6),
        pl.col("raining", "snowing", "heavy_precip", "fog", "thunder").fill_null(False))
    return h.with_columns(
        precip_3h_mm=pl.col("precip_mm").rolling_sum(3, min_samples=1),
        precip_day_mm=pl.col("precip_mm").cum_sum().over("local_date"),
        snow_24h=pl.col("snowing").cast(pl.Int8).rolling_max(24, min_samples=1).cast(pl.Boolean),
        freezing=pl.col("temp_c") <= 0)


if __name__ == "__main__":
    download()
    print(hourly_table().describe())
