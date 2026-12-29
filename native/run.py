"""Drive a Windows/Linux pair. SSH carries the worker and results only."""
import argparse
import datetime
import hashlib
import ipaddress
import json
import math
from pathlib import Path
import re
import statistics
import subprocess as sp
import threading

BASE = Path(__file__).resolve().parent
LOCAL = BASE / "target/release/mesh-link.exe"
PEER = BASE / "target-linux/release/mesh-link"
SIZES = [4, 8192, 16384, 32768, 65536, 1048576]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, why):
    if not condition:
        raise RuntimeError(why)


def parse(text, direction, trials, count):
    rows = []
    for line in text.splitlines():
        t, mode, size, warmup, *samples = line.split(",")
        n = min(count, (24 << 20) // int(size))
        values = list(map(int, samples))
        check(len(values) == n and min(values) > 0, "bad measurements")
        check(int(warmup) == min(100, max(4, n//10)), "bad warmup")
        rows.append(dict(direction=direction, trial=int(t), mode=mode,
                         size=int(size), warmup=int(warmup), ns=values))
    expected = [(t, m, s) for t in range(1, trials+1) for m in ("gpu", "host") for s in SIZES]
    check(sorted((r["trial"], r["mode"], r["size"]) for r in rows) == expected, "incomplete matrix")
    return rows


def summarize(rows):
    for d, size, mode in sorted({(r["direction"], r["size"], r["mode"]) for r in rows}):
        group = [r for r in rows if (r["direction"], r["size"], r["mode"]) == (d, size, mode)]
        ns = sorted(v for r in group for v in r["ns"])
        stats = {f"p{p}_us": ns[math.ceil(len(ns)*p/100)-1]/1000 for p in (50, 95, 99)}
        yield dict(direction=d, size=size, mode=mode, samples=len(ns), **stats,
                   mean_us=statistics.fmean(ns)/1000, maximum_us=max(ns)/1000)


def run_pair(args, ssh, binary, mode):
    params = [str(args.trials), str(args.count), mode]
    cmd = ssh + [binary, "listen", str(args.peer), str(args.local), str(args.peer_gpu), *params]
    with sp.Popen(cmd, stdout=sp.PIPE, stderr=sp.PIPE, text=True) as server:
        line = server.stdout.readline().strip()
        if not line.startswith("PORT "):
            raise RuntimeError(f"worker failed: {line} {server.stderr.read()}")
        port = int(line.split()[1])
        # Drain the worker as it runs, including when stdout exceeds the pipe capacity.
        output = []
        reader = threading.Thread(target=lambda: output.append(server.stdout.read()))
        reader.start()
        try:
            client = sp.run([LOCAL, "connect", f"{args.peer}:{port}", str(args.local),
                             str(args.local_gpu), *params], capture_output=True, text=True, timeout=300)
            server.wait(timeout=30)
        finally:
            if server.poll() is None:
                server.kill()
            reader.join()
        err = server.stderr.read()
    diagnostics = dict(peer=err.strip(), local=client.stderr.strip())
    if mode == "fault":
        check(server.returncode != 0 and client.returncode != 0
              and "activation mismatch row=4 byte=4096" in client.stderr
              and "receiver rejected batch" in err, diagnostics)
        print("PASS: one-bit fault detected on GPU readback and rejected by both endpoints.", flush=True)
        return diagnostics
    check(server.returncode == client.returncode == 0, diagnostics)
    rows = parse(output[0], "peer->local", args.trials, args.count)
    rows += parse(client.stdout, "local->peer", args.trials, args.count)
    return diagnostics, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alias", help="existing SSH host alias")
    parser.add_argument("local", type=ipaddress.IPv4Address)
    parser.add_argument("peer", type=ipaddress.IPv4Address)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--count", type=int, default=750)
    parser.add_argument("--peer-gpu", type=int, default=0)
    parser.add_argument("--local-gpu", type=int, default=0)
    args = parser.parse_args()
    check(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.alias), "use an SSH alias")
    check(1 <= args.count <= 10000 and 1 <= args.trials <= 20, "invalid run size")
    check(not args.out.exists() and args.out.parent.is_dir(), "choose a fresh output path")
    hashes = {str(p.relative_to(BASE)): digest(p) for p in
              [LOCAL, PEER, BASE/"Cargo.lock", BASE/"Cargo.toml", *sorted((BASE/"src").glob("*.rs")), Path(__file__).resolve()]}
    ssh = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=6", args.alias]
    scratch = sp.check_output(ssh + ["mktemp -d /var/tmp/mesh-link.XXXXXXXXXX"], text=True).strip()
    check(re.fullmatch(r"/var/tmp/mesh-link\.[a-zA-Z0-9]{10}", scratch), "unexpected temp directory")
    binary = scratch + "/mesh-link"
    try:
        sp.run(["scp", "-q", "-oBatchMode=yes", str(PEER), args.alias + ":" + binary], check=True)
        deployed = sp.check_output(ssh + ["chmod", "700", binary, "&&", "sha256sum", binary], text=True)
        check(deployed.split()[0] == hashes[str(PEER.relative_to(BASE))], "wrong peer binary")
        fault = run_pair(args, ssh, binary, "fault")
        diagnostics, rows = run_pair(args, ssh, binary, "run")
    finally:
        sp.run(ssh + ["rm", "-f", "--", binary, "&&", "rmdir", "--", scratch], check=True)
    summary = list(summarize(rows))
    result = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), alias=args.alias,
                  count=args.count, trials=args.trials, devices=diagnostics, negative_test=fault,
                  sha256=hashes, summary=summary, runs=rows)
    with args.out.open("x", encoding="utf-8") as fh:
        json.dump(result, fh)
    print(diagnostics)
    print("sender        bytes mode    n    mean    p50    p95    p99 (microseconds)")
    for r in summary:
        print(f"{r['direction']:12} {r['size']:7} {r['mode']:4} {r['samples']:5} "
              + " ".join(f"{r[k+'_us']:6.1f}" for k in ("mean", "p50", "p95", "p99")))


if __name__ == "__main__":
    main()
