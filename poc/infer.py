"""Local fixture service. Load only the locally trained demonstration artifact."""

import pickle
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from uuid import UUID
import pandas as pd
import numpy as np

with open("data/trained.bin", "rb") as stream:
    models, columns, pairs = pickle.load(stream)
frame = pd.read_csv("data/intervals.csv", dtype={"a": str, "b": str})
frame["day"] = 2  # Wednesday, 16 December 2026
if len(frame) != 48 or not set(zip(frame.a, frame.b)).issubset(pairs):
    raise ValueError("Expected the matched route 1 fixture")
features = pd.get_dummies(
    frame[["a", "b", "scheduled", "hour", "day"]], columns=["a", "b"], dtype=float
).reindex(columns=columns, fill_value=0)


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        job = str(UUID(self.path.removeprefix("/")))
        directory = Path("jobs", job)
        bounds = np.sort(
            np.maximum(1, np.stack([m.predict(features) for m in models])), axis=0
        )
        result = frame[["trip", "seq", "endseq", "scheduled"]].copy()
        result["seconds"] = bounds[1]
        temp = directory / "times.tmp"
        result.to_csv(temp, index=False)
        temp.replace(directory / "times.csv")
        self.send_response(200)
        self.end_headers()
        self.wfile.write(job.encode())


HTTPServer(("127.0.0.1", 18566), Handler).serve_forever()
