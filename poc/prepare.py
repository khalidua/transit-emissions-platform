"""Acquire the two dated reference inputs with digest checks, then fit locally."""

import hashlib
import subprocess
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
DATA.mkdir(exist_ok=True)


def acquire(name, url, digest):
    path = DATA / name
    if not path.is_file():
        temp = path.with_suffix(".download")
        subprocess.run(
            ["curl", "-fLsS", "--retry", "2", url, "-o", str(temp)], check=True
        )
        with temp.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                temp.unlink()
                raise ValueError(f"{name} source changed. Recover the dated input.")
        temp.replace(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected {name} digest")


acquire(
    "day.zip",
    "https://cdn.mbtace.com/archive/20261207.zip",
    "d5517a3cb116c08e4394164bafef99fc0ea3067e77a6d9880d6b3018adb6fafe",
)
acquire(
    "arc24",
    "https://www.arcgis.com/sharing/rest/content/items/96c77138c3144906bce93d0257531b6a/data",
    "dd45dbe56233d44fb8f8d41d8ec1e40d2d80c4261f4e95f691379aa4b47971fc",
)
for program, input_file in [("sample.py", "day.zip"), ("train.py", "arc24")]:
    subprocess.run(
        [sys.executable, str(DATA.parent / program), input_file], cwd=DATA, check=True
    )
