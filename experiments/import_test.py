import csv, math, io
from pathlib import Path
from collections import defaultdict

base = Path(__file__).resolve().parent
group = defaultdict(list)
for r in csv.DictReader(open(base / "rows.csv")):
    group[r["kind"], r["case"], r["f"]].append(r)
ref = list(csv.DictReader(open(base / "totals.csv")))
assert len(group) == len(ref) == 16
for t in ref:
    k = t["kind"], t["case"], t["f"]
    a = group[k]
    assert len(a) == 138 and len({x["trip"] for x in a}) == 6
    g = math.fsum(float(r["km"]) * (float(r["ef1"]) + float(r["ef2"])) / 2 for r in a)
    assert g > 0 and math.isclose(g, float(t["g"]), rel_tol=1e-8)
    print(*k, g, "PASS")


def read(rows, shares):
    if any(x < 0 or x > 1 for x in shares) or not math.isclose(
        sum(shares), 1, abs_tol=1e-9
    ):
        raise ValueError
    data = {}
    for r in rows:
        k = tuple(r[:10])
        a, b, c = map(float, r[10:13])
        if k[0] != "feedA" or k in data or not 0 < a <= b <= c or not math.isfinite(c):
            raise ValueError
        data[k] = (a, b, c)
    return data


row = [
    "feedA",
    "2026-12-16",
    "01",
    "0",
    "pattern1",
    "s1",
    "s2",
    "1",
    "weekday",
    "08",
    "40",
    "60",
    "120",
    "fixture",
    "v1",
]
s = io.StringIO()
csv.writer(s).writerow(row)
s.seek(0)
d = read(csv.reader(s), [0.5, 0.5])
assert d == read([row], [1])


def factor(key, scheduled):
    if key not in d:
        return "timetable", (1, 1, 1)
    return "fixture", tuple(scheduled / v for v in reversed(d[key]))


assert factor(tuple(row[:10]), 60) == ("fixture", (0.5, 1, 1.5))
assert factor(("missing",), 60)[0] == "timetable"
for rows, shares in [
    ([row, row], [1]),
    ([["feedB"] + row[1:]], [1]),
    ([row[:10] + ["0"] + row[11:]], [1]),
    ([row[:10] + ["70"] + row[11:]], [1]),
    ([row], [0.3, 0.5]),
]:
    try:
        read(rows, shares)
    except ValueError:
        continue
    raise AssertionError
print("CSV round trip, reciprocal order, fallback, 5 invalid cases PASS")
