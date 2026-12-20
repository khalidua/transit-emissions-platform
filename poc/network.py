import os, time, uuid, requests, json

client = requests.Session()
base = "http://127.0.0.1:18565/api/"
client.post(
    base + "login", json=dict(user="analyst", password=os.environ["DEMO_ANALYST"])
).raise_for_status()
for n in [1, 2, 2, 1, 1, 2]:
    start = time.monotonic()
    res = client.post(
        base + "analyses",
        json=dict(key=str(uuid.uuid4()), mode="day", fleet="A", lanes=n),
    )
    res.raise_for_status()
    run = res.json()["id"]
    while time.monotonic() - start < 300:
        data = client.get(base + "jobs/" + run).json()
        if data["status"] not in ("queued", "running"):
            break
        time.sleep(0.2)
    print(json.dumps(dict(data, elapsed=time.monotonic() - start, lanes=n)), flush=True)
    assert data["status"] == "succeeded"
