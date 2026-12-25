"""Step 4: lock the validation choices and the model files before the 2025 test is opened."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.ai1.phase2_2.common import LAGS, OUT, PLANS


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(out: Path = OUT, lags: list[int] = LAGS) -> dict:
    p = out / "selection.json"
    if p.exists():
        raise SystemExit(f"{p} exists: the selection is already frozen")
    v = {lag: json.loads((out / f"val_lag{lag}.json").read_text()) for lag in lags}
    sel = {"plan_sha256": sha(PLANS / "plan.json"),
           "ages": {str(lag): {k: x[k] for k in ("chosen", "blend_w", "validation_mae", "B1_time", "B0")} for lag, x in v.items()},
           "validation_coverage_p10_p90": v[0]["validation_coverage_p10_p90"],
           "models": {f.name: sha(f) for f in sorted((out / "models").glob("*.txt"))}}
    p.write_text(json.dumps(sel, indent=1))
    return sel


def load_selection(out: Path = OUT) -> dict:
    """The frozen selection. Refuses a changed plan or a changed model file."""
    sel = json.loads((out / "selection.json").read_text())
    if sel["plan_sha256"] != sha(PLANS / "plan.json"):
        raise ValueError("plans/plan.json was changed after the selection was frozen")
    for name, h in sel["models"].items():
        if sha(out / "models" / name) != h:
            raise ValueError(f"{name} was changed after the selection was frozen")
    return sel


if __name__ == "__main__":
    print(json.dumps(freeze()["ages"], indent=1))
