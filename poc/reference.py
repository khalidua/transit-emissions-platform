"""Run from poc after the browser test. Build factors from the actual matched intervals."""

import json
from pathlib import Path
import subprocess
import sys
import pandas as pd

log = Path(sys.argv[1]).resolve()
result = next(
    json.loads(line)
    for line in log.read_text().splitlines()
    if line.startswith("{") and json.loads(line)["mode"] == "model"
)
times = pd.read_csv(Path("jobs", result["id"], "times.csv"))
if len(times) != 48 or times.duplicated(["trip", "seq"]).any():
    raise ValueError("Invalid interval keys")
# Only the median enters this reference. The original protocol also uses archived low/high cases.
for col in ["lo", "mid", "hi"]:
    times[col] = times.scheduled / times.seconds
times.to_csv("data/learned.csv", index=False)
subprocess.run(
    ["R", "--vanilla", "-s", "-f", "../../experiments/reference.R"],
    cwd="data",
    check=True,
)
subprocess.run([sys.executable, "../../experiments/check.py"], cwd="data", check=True)
subprocess.run(
    [sys.executable, "../experiments/compare.py", str(log), "data/totals.csv", "jobs"],
    check=True,
)
