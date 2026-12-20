import csv, zipfile, io, hashlib, sys

path = sys.argv[1]
print("feed", hashlib.sha256(open(path, "rb").read()).hexdigest())
z = zipfile.ZipFile(path)


def read(n):
    return csv.DictReader(io.TextIOWrapper(z.open(n + ".txt"), encoding="utf-8-sig"))


date = "20261216"
active = {
    r["service_id"]
    for r in read("calendar")
    if r["start_date"] <= date <= r["end_date"] and r["wednesday"] == "1"
}
for r in read("calendar_dates"):
    if r["date"] == date:
        (active.add if r["exception_type"] == "1" else active.discard)(r["service_id"])
trips = [r for r in read("trips") if r["route_id"] == "1" and r["service_id"] in active]
ids = sum(
    [sorted(r["trip_id"] for r in trips if r["direction_id"] == d)[:3] for d in "01"],
    [],
)
print("eligible", len(trips), "selected", ids)
assert len(ids) == 6
shapes = {r["shape_id"] for r in trips if r["trip_id"] in ids}
times = [r for r in read("stop_times") if r["trip_id"] in ids]
stops = {r["stop_id"] for r in times}
with zipfile.ZipFile("sample.zip", "w", 8) as out:
    for n, k, s in [
        ("agency", None, None),
        ("routes", "route_id", {"1"}),
        ("trips", "trip_id", ids),
        ("calendar", None, None),
        ("calendar_dates", None, None),
        ("shapes", "shape_id", shapes),
        ("stops", "stop_id", stops),
        ("stop_times", None, None),
    ]:
        rows = (
            times if n == "stop_times" else [r for r in read(n) if not k or r[k] in s]
        )
        f = io.StringIO()
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
        out.writestr(n + ".txt", f.getvalue())
        print(n, len(rows))


def sec(t):
    h, m, s = map(int, t.split(":"))
    return h * 3600 + m * 60 + s


with open("intervals.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        ["trip", "seq", "endseq", "a", "b", "scheduled", "hour", "lo", "mid", "hi"]
    )
    for t in ids:
        pts = sorted(
            [r for r in times if r["trip_id"] == t and r["checkpoint_id"]],
            key=lambda r: int(r["stop_sequence"]),
        )
        for j, (a, b) in enumerate(zip(pts, pts[1:])):
            s = sec(a["departure_time"])
            dt = sec(b["arrival_time"]) - s
            assert dt > 0
            w.writerow(
                [
                    t,
                    a["stop_sequence"],
                    b["stop_sequence"],
                    a["stop_id"],
                    b["stop_id"],
                    dt,
                    s // 3600,
                    *(
                        [1, 1, 1]
                        if j == 0
                        else [dt / (dt * q) for q in (1.6, 1.25, 0.8)]
                    ),
                ]
            )
