import pandas as pd, numpy as np

d = pd.read_csv("rows.csv")
d["ref"] = d.km * (d.ef1 + d.ef2) / 2
k = ["kind", "case", "f"]
a = d.groupby(k).agg(
    g=("g", "sum"),
    km=("km", "sum"),
    rows=("g", "size"),
    ref=("ref", "sum"),
    clips=("clipped", "sum"),
)
a["regroup"] = d.groupby(k + ["trip"]).g.sum().groupby(level=[0, 1, 2]).sum()
assert (
    np.isfinite(d[["speed", "g", "km", "ref"]]).all().all()
    and d.speed.between(2, 80).all()
)
assert a.g.min() > 0 and a.km.nunique() == 1 and len(a) >= 10
for c in ("ref", "regroup"):
    np.testing.assert_allclose(a.g, a[c], atol=0, rtol=1e-8)
b = a.loc["intervals"].g.unstack()
np.testing.assert_allclose(b.loc["reload"], b.loc["schedule"], atol=0, rtol=1e-8)
assert abs(b.A / b.A.schedule - 1).max() > 0.001 and b.A.schedule != b.B.schedule
print(a)
print("largest relative arithmetic residual", abs(a.ref / a.g - 1).max())
a.to_csv("totals.csv")
