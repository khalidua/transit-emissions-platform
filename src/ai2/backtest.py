"""AI 2: rolling-backtest machinery shared by Phase 5.0 (success criteria), 5.1 (baselines) and 5.2–5.3 (models).

A forecast is made at an origin year T (only data from years <= T may be used) for the target year T + h.
Which agency-years are scored, the baselines N0 / N1 / N2 and the error measures are defined here once, so every
method is scored on exactly the same rows in exactly the same way. Definitions: docs/A2_phase5_0_success_criteria.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.ntd.io import ROOT

PANEL = ROOT / "data" / "interim" / "ai2_phase4_1" / "agency_year_panel.parquet"
HISTORY_YEARS = 5        # baselines and history features look back at most 5 years (T-4 .. T)
MIN_HISTORY = 3          # at least 3 usable years in that window, in the same series segment, including T
BASELINES = ("N0", "N1", "N2")
APE_CAP = 1.0           # each row's % error counts at most 100% (fleets going electric approach 0 t CO2)


def load_panel(path=PANEL) -> pd.DataFrame:
    p = pd.read_parquet(path)
    p["size_class"] = pd.cut(p["active_buses"], [0, 50, 250, np.inf], labels=["10-50", "51-250", ">250"]).astype(str)
    p["fuel_mix"] = fuel_mix(p)
    return p


def fuel_mix(p: pd.DataFrame) -> pd.Series:
    """Fuel-mix group from the reported fuel (more reliable than the inventory's fuel labels).
    electric: >= 20% of active buses battery-electric; CNG: >= 50% of CO2 from CNG;
    diesel: >= 80% of CO2 from diesel, biodiesel or renewable diesel; gasoline: >= 50% from gasoline or LPG; else mixed."""
    co2 = p["co2_t"].where(p["co2_t"] > 0)
    cng = p["cng_gal"] * 0.05444 * 123.57 / 1000 / co2
    dsl = (p["diesel_gal"] * 10.21 + p["biodiesel_gal"] * 9.45 + p["other_gal"] * 10.21) / 1000 / co2
    out = np.select([p["share_bev"].fillna(0) >= 0.2, cng >= 0.5, dsl >= 0.8, p["light_fuel_share"] >= 0.5],
                    ["electric", "CNG", "diesel", "gasoline"], "mixed")
    return pd.Series(out, index=p.index)


def history(p: pd.DataFrame, origin: int) -> pd.DataFrame:
    """Usable rows of years origin-4 .. origin that lie in the same series segment as the origin year."""
    org = p[(p["report_year"] == origin) & p["usable"]][["ntd_id", "segment"]]
    h = p[p["usable"] & p["report_year"].between(origin - HISTORY_YEARS + 1, origin)]
    return h.merge(org, on=["ntd_id", "segment"])


def eligible(p: pd.DataFrame, origin: int, horizon: int) -> pd.DataFrame:
    """Scored agency-years for one window: the origin year and the target year are usable, they lie in the same series
    segment (no gap, merger or reporting change in between), the agency has >= MIN_HISTORY usable years in the
    history window, and the target CO2 is > 0 (a fully electric fleet has no tailpipe CO2, so % error is undefined)."""
    n = history(p, origin).groupby("ntd_id").size().rename("n_hist")
    org = p[(p["report_year"] == origin) & p["usable"]]
    tgt = p[(p["report_year"] == origin + horizon) & p["usable"] & (p["co2_t"] > 0)]
    keep = ["ntd_id", "segment", "co2_t", "vrm", "intensity_kg_vrm", "size_class", "fuel_mix", "active_buses"]
    e = org[keep].merge(tgt[["ntd_id", "segment", "co2_t", "covid"]], on=["ntd_id", "segment"], suffixes=("_origin", ""))
    e = e.merge(n, on="ntd_id")
    e = e[e["n_hist"] >= MIN_HISTORY].copy()
    e.insert(1, "origin", origin)
    e.insert(2, "horizon", horizon)
    e.insert(3, "target_year", origin + horizon)
    return e.reset_index(drop=True)


def _trend(h: pd.DataFrame, col: str, at: int) -> pd.Series:
    """Per agency: ordinary least-squares straight line of `col` on year, evaluated at year `at` (>= 0)."""
    def one(g):
        x, y = g["report_year"].to_numpy(float), g[col].to_numpy(float)
        b = np.polyfit(x, y, 1)
        return max(np.polyval(b, at), 0.0)
    return h.groupby("ntd_id").apply(one, include_groups=False)


def baselines(p: pd.DataFrame, origin: int, horizon: int) -> pd.DataFrame:
    """Eligible rows of one window with the three baseline forecasts of CO2 (t).
    N0: CO2 of the origin year. N1: straight-line trend of CO2 over the history window.
    N2: straight-line trend of revenue miles x straight-line trend of CO2 per revenue mile."""
    e = eligible(p, origin, horizon)
    h = history(p, origin)
    h = h[h["ntd_id"].isin(e["ntd_id"])]
    t = origin + horizon
    e["N0"] = e["co2_t_origin"]
    e["N1"] = e["ntd_id"].map(_trend(h, "co2_t", t))
    e["N2"] = e["ntd_id"].map(_trend(h, "vrm", t) * _trend(h, "intensity_kg_vrm", t) / 1000)
    return e


def run_baselines(p: pd.DataFrame, origins, horizon: int) -> pd.DataFrame:
    return pd.concat([baselines(p, o, horizon) for o in origins], ignore_index=True)


# ---------------------------------------------------------------- error measures
def ape(df: pd.DataFrame, method: str, actual: str = "co2_t", cap: float | None = APE_CAP) -> pd.Series:
    """Absolute percentage error per row, capped at `cap` (None = uncapped)."""
    e = (df[method] - df[actual]).abs() / df[actual]
    return e if cap is None else e.clip(upper=cap)


def scores(df: pd.DataFrame, methods, actual: str = "co2_t") -> pd.DataFrame:
    """cMAPE (primary: mean % error with each row capped at 100%), uncapped MAPE, median APE,
    WAPE (= total absolute error / total actual: weighted by agency size), MAE (t) and the error of the summed total."""
    a = df[actual]
    rows = []
    for m in methods:
        err = (df[m] - a).abs()
        rows.append({"method": m, "n": len(df), "cMAPE": ape(df, m, actual).mean(), "MAPE": (err / a).mean(),
                     "median_APE": (err / a).median(),
                     "WAPE": err.sum() / a.sum(), "MAE_t": err.mean(),
                     "total_error": df[m].sum() / a.sum() - 1})
    return pd.DataFrame(rows).set_index("method")


def bootstrap_ratio(df: pd.DataFrame, model: str, base: str, actual: str = "co2_t", n: int = 1000,
                    seed: int = 20261205) -> tuple[float, float, float]:
    """cMAPE(model) / cMAPE(base) - 1 with a 95% interval from resampling agencies (all of an agency's rows together,
    because one agency's errors in different years are related). Negative = the model is better."""
    ape_m = ape(df, model, actual).groupby(df["ntd_id"]).sum()
    ape_b = ape(df, base, actual).groupby(df["ntd_id"]).sum()
    sm, sb = ape_m.to_numpy(), ape_b.loc[ape_m.index].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sm), size=(n, len(sm)))
    r = sm[idx].sum(1) / sb[idx].sum(1) - 1                        # same rows for both: MAPE ratio = APE-sum ratio
    return sm.sum() / sb.sum() - 1, float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def coverage(df: pd.DataFrame, lo: str, hi: str, actual: str = "co2_t") -> float:
    """Share of scored rows whose actual value lies inside the forecast range [lo, hi]."""
    return float(((df[lo] <= df[actual]) & (df[actual] <= df[hi])).mean())


def panel_fingerprint(p: pd.DataFrame) -> str:
    """SHA-256 of the panel's content that defines the evaluation (keys, target, miles, usability, segments), independent
    of the Parquet file's bytes, so a rebuild with other library versions keeps the same fingerprint."""
    import hashlib
    cols = ["ntd_id", "report_year", "co2_t", "vrm", "usable", "segment"]
    k = p[cols].sort_values(["ntd_id", "report_year"]).reset_index(drop=True)
    k["co2_t"], k["vrm"] = k["co2_t"].round(3), k["vrm"].round(0)
    return hashlib.sha256(k.to_csv(index=False).encode()).hexdigest()
