"""Compare actual Java jobs against standalone six-trip outputs."""

from pathlib import Path
import json
import math
import sys
import csv

log, totals, jobs = map(Path, sys.argv[1:])
table = {(r["kind"], r["case"], r["f"]): r for r in csv.DictReader(totals.open())}
results = [
    json.loads(line) for line in log.read_text().splitlines() if line.startswith("{")
]
assert len(results) == 4 and len({(r["mode"], r["fleet"]) for r in results}) == 4
for result in results:
    prefix = (
        ("intervals", "schedule")
        if result["mode"] == "schedule"
        else ("learned", "mid")
    )
    ref = table[(*prefix, result["fleet"])]
    records = list(csv.DictReader((jobs / result["id"] / "lane1").open()))
    assert (
        len(records) == int(ref["rows"]) == 138
        and len({r["trip"] for r in records}) == 6
    )
    assert math.isclose(float(ref["g"]), result["grams"], rel_tol=1e-8)
    assert math.isclose(float(ref["km"]), result["km"], rel_tol=1e-8)
    print("PASS", result["mode"], result["fleet"], result["grams"])
