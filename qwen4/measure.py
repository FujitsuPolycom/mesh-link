"""Replay saved Qwen4 boundary tensors on the rtx5090-host -> workstation 1 GbE path."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess as sp
import threading

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
LOCAL = "192.0.2.11"
PEER = "192.0.2.10"
SSH = ["ssh", "-oBatchMode=yes", "-oConnectTimeout=6", "-T", "rtx5090-host"]
MATRIX = {1: 600, 4: 150, 32: 24, 64: 9, 512: 3}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run():
    directory = (CACHE / "peer.txt").read_text().strip()
    check(
        re.fullmatch(r"/var/tmp/models/mesh-qwen4\.[a-zA-Z0-9]{10}", directory),
        "unexpected peer",
    )
    cmd = SSH + ["cd", directory + "/frames", "&&"]
    remote = {
        item.split()[1]: item.split()[0]
        for item in sp.check_output(
            cmd + ["sha256sum", "mesh-carry", "*.bf16"], text=True
        ).splitlines()
    }
    check(len(remote) == 16, "incomplete frame set")
    files = [
        ROOT / "src/main.rs",
        ROOT / "target/release/mesh-carry.exe",
        ROOT / "target-linux/release/mesh-carry",
        ROOT / "probe.py",
        ROOT / "replay.json",
        ROOT / "measure.py",
        ROOT.parent / "native/src/lib.rs",
        ROOT.parent / "native/src/cuda.rs",
        *sorted((CACHE / "frames").glob("*.bf16")),
    ]
    hashes = {f.relative_to(ROOT.parent).as_posix(): sha(f) for f in files}
    for path in files:
        if path.name in remote:
            check(sha(path) == remote[path.name], path.name)
    with sp.Popen(
        cmd + ["./mesh-carry", "listen", PEER, LOCAL],
        stdout=sp.PIPE,
        stderr=sp.PIPE,
        text=True,
    ) as server:
        first = server.stdout.readline().split()
        check(
            len(first) == 2 and first[0] == "PORT" and first[1].isdigit(),
            "listener failed",
        )
        buf = []
        reader = threading.Thread(target=lambda: buf.append(server.stdout.read()))
        reader.start()
        try:
            client = sp.run(
                [files[1], first[1], LOCAL, PEER],
                cwd=CACHE / "frames",
                capture_output=True,
                text=True,
                timeout=150,
            )
            check(client.returncode == 0, client.stderr)
            check(server.wait(timeout=30) == 0, server.stderr.read())
        finally:
            if server.poll() is None:
                server.kill()
            reader.join()
    return hashes, buf[0]


def analyze(output, *, live=False):
    rows = []
    reference = {
        r["rows"]: r for r in json.loads((ROOT / "replay.json").read_text())["results"]
    }
    for line in output.splitlines():
        n, rep, size, warm, ns = line.split(" ", 4)
        n, rep, size, warm, ns = int(n), int(rep), int(size), int(warm), json.loads(ns)
        check(
            len(ns) == MATRIX[n] and min(ns) > 0 and warm == max(1, len(ns) // 10),
            "invalid samples",
        )
        check(
            size in (reference[n]["full_bytes"], reference[n]["residual_bytes"]),
            "invalid frame",
        )
        rows.append(
            dict(
                rows=n,
                trial=rep,
                compact=size == reference[n]["residual_bytes"],
                bytes=size,
                warmup=warm,
                ns=ns,
            )
        )
    check(
        sorted((r["rows"], r["trial"], r["compact"]) for r in rows)
        == [(n, t, c) for n in MATRIX for t in range(4) for c in (False, True)],
        "missing trial",
    )
    summary = []
    for n in MATRIX:
        row = {"rows": n}
        for compact in (False, True):
            group = [r for r in rows if r["rows"] == n and r["compact"] == compact]
            ns = sorted(t for r in group for t in r["ns"])
            row["compact" if compact else "original"] = dict(
                n=len(ns),
                mean_us=statistics.fmean(ns) / 1000,
                median_us=statistics.median(ns) / 1000,
                p95_us=ns[math.ceil(len(ns) * 0.95) - 1] / 1000,
                trial_means_us=[statistics.fmean(r["ns"]) / 1000 for r in group],
            )
        saving = row["original"]["mean_us"] - row["compact"]["mean_us"]
        if live:
            row["measured_mean_saving_us"] = saving
        else:
            row["rebuild_gpu_us"] = reference[n]["median_us"]
            row["estimated_mean_saving_us"] = saving - row["rebuild_gpu_us"]
        print(
            n,
            "rows, mean round-trip us, full and compact",
            round(row["original"]["mean_us"], 2),
            round(row["compact"]["mean_us"], 2),
        )
        summary.append(row)
    return dict(
        verified_including_warmups=sum(len(r["ns"]) + r["warmup"] for r in rows),
        summary=summary,
        runs=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    check(not args.out.exists(), "choose a fresh output path")
    hashes, raw = run()
    report = analyze(raw)
    report["sha256"] = hashes
    with args.out.open("x") as out:
        json.dump(report, out)
