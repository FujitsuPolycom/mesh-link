"""Launch the GPU peer once draft.py --wire prints its temporary port."""

import json
import math
import re
import statistics
import subprocess as sp
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
lookup = "--lookup" in sys.argv
port = int(sys.argv[1])
out = Path(sys.argv[2])
if out.exists() or not 1024 <= port <= 65535:
    raise ValueError("choose a valid port and a new output path")
exe = root / "target/release/dspark-client"


def ssh(cmd):
    return sp.check_output(["ssh", "-T", "rtx4080s-host", cmd], text=True, timeout=65)


directory = ssh("mktemp -d /var/tmp/dspark.XXXXXXXXXX").strip()
if not re.fullmatch(r"/var/tmp/dspark[.][0-9A-Za-z]{10}", directory):
    raise RuntimeError(directory)
try:
    sp.run(["scp", "-q", exe, "rtx4080s-host:" + directory + "/client"], check=True)
    data = ssh(
        f"cd {directory} && chmod 700 client && ./client {port}"
        + (" lookup" if lookup else "")
    )
finally:
    ssh(f"rm -f -- {directory}/client && rmdir -- {directory}")
runs = []
for line in data.splitlines():
    mode, values = line.split(" ", 1)
    runs.append(dict(mode=int(mode), ns=json.loads(values)))
assert [r["mode"] for r in runs] == [0, 1, 1, 0] + ([2, 2] if lookup else []) and all(
    len(r["ns"]) == 300 for r in runs
)
result = dict(request_bytes=9232, response_bytes=56, warmup_per_group=30, runs=runs)
if lookup:
    result.update(lookup_request_bytes=84, lookup_reply_bytes=80)
for i, name in enumerate(["transfer", "draft"] + (["lookup"] if lookup else [])):
    ms = sorted(t / 1e6 for r in runs if r["mode"] == i for t in r["ns"])
    result[name] = dict(
        median_ms=statistics.median(ms),
        p95_ms=ms[math.ceil(0.95 * len(ms)) - 1],
        mean_ms=statistics.mean(ms),
    )
    print(name, result[name])
out.write_text(json.dumps(result))
