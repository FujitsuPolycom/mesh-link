"""Collect closeout evidence from the three workers and the 5090."""

import json
import subprocess as sp
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

here = Path(__file__).resolve().parent
cache = here.parent.parent / "cache"
paths = json.loads((cache / "tp3paths.json").read_text())
out = here / sys.argv[1]
out.mkdir(exist_ok=True)


def fetch(i):
    host = f"spark-{i + 1}"
    d = paths[i]
    for name in (
        "native.log",
        "native.exit",
        "index-probe.json"
        if "--repeat" in sys.argv
        else "branch.json"
        if "--branch" in sys.argv
        else "reads.json"
        if "--reads" in sys.argv
        else "depth.json"
        if "--depth" in sys.argv
        else "pair.json"
        if "--pair" in sys.argv
        else "suite.json"
        if "--suite" in sys.argv
        else "actual.json",
    ):
        sp.run(["scp", "-q", f"{host}:{d}/{name}", out / f"r{i}-{name}"], check=True)


with ThreadPoolExecutor(3) as pool:
    list(pool.map(fetch, range(3)))
if "--repeat" in sys.argv:
    sys.exit(0)
d = (cache / "peer.txt").read_text().strip()
sp.run(
    [
        "scp",
        "-q",
        f"rtx5090-host:{d}/ring03/"
        + (
            "tree-steps.json"
            if "--branch" in sys.argv
            else (
                "pair-steps.json" if "--pair" in sys.argv else "pipeline-7-steps.json"
            )
        ),
        out / "peer.json",
    ],
    check=True,
)
