"""Validate six runs including the digest of all stored (trip, sequence) keys."""

import json
import math
import statistics
import sys
from pathlib import Path

lines = Path(sys.argv[1]).read_text().splitlines()
runs = [json.loads(line) for line in lines if line.startswith("{")]
ids = [line.split("|") for line in lines if "|14693|" in line]
assert len(ids) == len(runs) == 6 and len({entry[2] for entry in ids}) == 1
for run in runs:
    assert run["segments"] == 380243 and run["status"] == "succeeded"
    for key in ["km", "grams"]:
        assert math.isclose(runs[0][key], run[key], rel_tol=1e-8)
for lanes in (1, 2):
    times = [r["elapsed"] for r in runs if r["lanes"] == lanes]
    assert len(times) == 3
    print("PASS", lanes, "lanes, median seconds", statistics.median(times))
