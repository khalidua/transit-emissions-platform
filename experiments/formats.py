import pyarrow as pa, pyarrow.csv as csv, pyarrow.parquet as pq, pyarrow.ipc as ipc, duckdb, tempfile, time, json, statistics, os

n = 380243
t = pa.table(
    dict(
        route=[f"R{i % 177:03}" for i in range(n)],
        segment=range(n),
        hour=[i % 24 for i in range(n)],
        p10=[i % 150 + 40 for i in range(n)],
        p50=[i % 150 + 60 for i in range(n)],
        p90=[i % 150 + 90 for i in range(n)],
    )
)
conn = duckdb.connect()
conn.execute("set threads=2")
pa.set_cpu_count(2)


def arrowwrite(t, p):
    with ipc.new_file(p, t.schema) as w:
        w.write_table(t)


ops = [
    ("csv", csv.write_csv, csv.read_csv),
    ("parquet", pq.write_table, pq.read_table),
    ("ipc", arrowwrite, lambda p: ipc.open_file(p).read_all()),
]
times = {x: [] for x, _, _ in ops}
with tempfile.TemporaryDirectory() as d:
    for i in range(-1, 3):
        for m, write, read in ops[i:] + ops[:i]:
            p = d + "/t." + m
            a = time.perf_counter()
            write(t, p)
            b = time.perf_counter()
            r = read(p)
            c = time.perf_counter()
            assert t.equals(r)
            conn.register("v", r)
            q = time.perf_counter()
            res = conn.execute(
                "select hour,sum(p50) from v group by hour order by hour"
            ).fetchall()
            e = time.perf_counter()
            assert res == [
                (j, sum(i % 150 + 60 for i in range(j, n, 24))) for j in range(24)
            ]
            if i >= 0:
                times[m].append(
                    [
                        os.path.getsize(p),
                        round((b - a) * 1000, 2),
                        round((c - b) * 1000, 2),
                        round((e - q) * 1000, 2),
                    ]
                )
for m in times:
    print(m, times[m], list(map(statistics.median, zip(*times[m]))))
