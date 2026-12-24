import datetime as dt

import numpy as np
import polars as pl
import pytest

from src.ai3 import scale as s
from src.ai3.pilot import fiscal_year


def table(gap, fuel, **cols):
    n = len(gap)
    base = {f: np.zeros(n) for f in s.FEATURES} | {"cng": np.array([f == "CNG" for f in fuel], float)} | cols
    return pl.DataFrame({"gap": gap, "fuel": fuel, **base})


def test_closest_capture_is_inside_the_fiscal_year():
    y = fiscal_year(dt.date(2025, 6, 30))
    assert s.closest(["20240630000000", "20240801000000", "20250201000000", "20250701000000"], y) == "20250201000000"
    assert s.closest(["20240630000000", "20250701000000"], y) is None


def test_correction_per_fuel_uses_the_other_agencies_only():
    t = s.corrections(table([1.2, 1.2, 1.2, 0.9, 0.9, 1.8], ["D", "D", "D", "CNG", "CNG", "CNG"]))
    assert t["C_per_fuel"][0] == pytest.approx(0)
    assert t["C_per_fuel"][5] == pytest.approx(100 * (1 - 0.9 / 1.8))   # corrected with 0.9, not with its own gap
    assert t["A_alone"][5] == pytest.approx(100 * (1 - 1 / 1.8))


def test_signal_method_finds_a_real_pattern_and_not_noise():
    rng = np.random.default_rng(1)
    cold = rng.normal(size=60)
    real = s.corrections(table(np.exp(.2 + .15 * cold), ["D", "CNG"] * 30, hdd=cold))
    assert s.compare(real, "D_signal", "C_per_fuel")[2] < -50
    noise = s.corrections(table(np.exp(rng.normal(.2, .15, 60)), ["D", "CNG"] * 30, hdd=cold))
    assert s.compare(noise, "D_signal", "C_per_fuel")[2] > 0
