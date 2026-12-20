import sys, zipfile, io, pandas as pd, numpy as np, sklearn, hashlib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

print(pd.__version__, np.__version__, sklearn.__version__)
z = zipfile.ZipFile(sys.argv[1])
frames = []
for m in range(1, 5):
    with z.open(next(k for k in z.namelist() if k.endswith("-%02d.csv" % m))) as f:
        s = io.BytesIO(
            next(f) + b"".join(r for r in f if r.split(b",", 2)[1] in (b"01", b"1"))
        )
        frames.append(pd.read_csv(s, dtype={"stop_id": str}))
p = pd.concat(frames, ignore_index=True)
print("raw", len(p))
keys = ["service_date", "direction_id", "half_trip_id"]
order = keys + ["time_point_order"]
p = p.dropna(subset=keys + ["stop_id", "scheduled", "actual"]).sort_values(order)
p = p[~p.duplicated(order, keep=False)].copy()
for k in ["actual", "scheduled"]:
    p[k] = (
        pd.to_datetime(p[k], utc=True) - pd.Timestamp("1900-01-01", tz="UTC")
    ).dt.total_seconds()
n = p.groupby(keys).shift(-1)
d = pd.DataFrame(
    dict(
        a=p.stop_id,
        b=n.stop_id,
        scheduled=n.scheduled - p.scheduled,
        hour=p.scheduled // 3600,
        day=pd.to_datetime(p.service_date).dt.dayofweek,
        y=n.actual - p.actual,
        date=p.service_date,
    )
)
d = d[
    (n.time_point_order - p.time_point_order == 1)
    & (d.scheduled > 0)
    & (d.y > 0)
    & (d.y <= 1800)
]
tr = d[d.date < "2024-04-01"]
te = d[d.date >= "2024-04-01"]
print("train/test", len(tr), len(te))


def score(name, v):
    e = v - te.y
    print(name, "MAE RMSE", np.abs(e).mean(), np.sqrt((e**2).mean()))


score("schedule", te.scheduled)


def lookup(d):
    k = ["a", "b", "hour", "weekend"]
    return (
        d.assign(weekend=d.day >= 5)
        .join(tr.assign(weekend=tr.day >= 5).groupby(k).y.median().rename("med"), on=k)
        .med
    )


score("median", lookup(te).fillna(te.scheduled))


def x(d):
    return pd.get_dummies(
        d[["a", "b", "scheduled", "hour", "day"]], columns=["a", "b"], dtype=float
    )


X = x(tr)


def feat(d):
    return x(d).reindex(columns=X.columns, fill_value=0)


score(
    "ridge", make_pipeline(StandardScaler(), Ridge(10)).fit(X, tr.y).predict(feat(te))
)
from lightgbm import LGBMRegressor

models = [
    LGBMRegressor(
        objective="quantile",
        alpha=q,
        n_estimators=70,
        num_leaves=15,
        learning_rate=0.1,
        random_state=24,
        n_jobs=1,
        verbosity=-1,
    ).fit(X, tr.y)
    for q in [0.1, 0.5, 0.9]
]


def pred(d):
    return np.sort(
        np.maximum(1, np.stack([m.predict(feat(d)) for m in models])), axis=0
    )


l, m, h = pred(te)
score("boost", m)
print("coverage", ((l <= te.y) & (te.y <= h)).mean())
import pickle, resource

with open("trained.bin", "wb") as f:
    pickle.dump((models, X.columns, set(zip(tr.a, tr.b))), f)
print("train peak KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
