"""Coordinate a short synthetic GPU feedback exchange without installing remote tools."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess as sp

ROOT = Path(__file__).resolve().parent
SSH = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=5"]


def launch(out):
    exe = ROOT / "target/release/draft-link"
    sha = hashlib.sha256(exe.read_bytes()).hexdigest()
    paths = {}
    with ExitStack() as stack:
        for node in ["rtx4080s-host", "rtx5090-host"]:
            d = sp.check_output(
                SSH + [node, "mktemp -d /var/tmp/mtp-link.XXXXXXXXXX"], text=True
            ).strip()
            if not re.fullmatch("/var/tmp/mtp-link[.][A-Za-z0-9]{10}", d):
                raise RuntimeError(d)
            p = d + "/test"
            paths[node] = p
            stack.callback(
                sp.run, SSH + [node, f"rm -f -- {p} && rmdir -- {d}"], check=True
            )
            sp.run(["scp", "-q", exe, node + ":" + p], check=True)
            remote = sp.check_output(
                SSH + [node, "chmod", "700", p, "&&", "sha256sum", p], text=True
            )
            if remote.split()[0] != sha:
                raise RuntimeError("wrong remote binary")
        server = stack.enter_context(
            sp.Popen(
                SSH + ["rtx4080s-host", paths["rtx4080s-host"], "draft"], stdout=sp.PIPE, text=True
            )
        )
        line = server.stdout.readline().strip()
        if not re.fullmatch("PORT [0-9]+", line):
            raise RuntimeError(line)
        raw = sp.check_output(
            SSH + ["rtx5090-host", paths["rtx5090-host"], line.split()[1]], text=True, timeout=100
        )
        if server.wait(timeout=20) != 0:
            raise RuntimeError("draft failed")
    rows = []
    for line in raw.splitlines():
        trial, req, resp, warm, samples = line.split(" ", 4)
        rows.append(
            dict(
                trial=int(trial),
                request=int(req),
                response=int(resp),
                warmup=int(warm),
                ns=json.loads(samples),
            )
        )
    if len(rows) != 28:
        raise RuntimeError("missing case")
    summary = []
    for req, resp in sorted(set((r["request"], r["response"]) for r in rows)):
        group = [r for r in rows if r["request"] == req and r["response"] == resp]
        if sorted(g["trial"] for g in group) != [0, 1, 2, 3]:
            raise RuntimeError("missing repeat")
        values = sorted(n for g in group for n in g["ns"])

        def p(x):
            return values[math.ceil(len(values) * x) - 1] / 1000

        summary.append(
            dict(
                request=req,
                response=resp,
                count=len(values),
                p50_us=p(0.5),
                p95_us=p(0.95),
                p99_us=p(0.99),
                mean_us=statistics.fmean(values) / 1000,
            )
        )
        print(
            req,
            resp,
            len(values),
            round(p(0.5), 1),
            round(p(0.95), 1),
            round(p(0.99), 1),
        )
    out.write_text(json.dumps(dict(sha256=sha, summary=summary, runs=rows)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("choose a fresh result")
    launch(a.out)
