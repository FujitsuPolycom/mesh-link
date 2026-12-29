"""Coordinate two Linux peers from a third machine with existing SSH aliases."""
import argparse
import datetime
import hashlib
import ipaddress
import json
from pathlib import Path
import subprocess

import handoff


def open_worker(alias, source, *args):
    worker = subprocess.Popen(
        ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=6", "--", alias,
         "python3", "-", *map(str, args)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    worker.stdin.write(source)
    worker.stdin.close()
    return worker


def read_worker(worker):
    report = json.load(worker.stdout)
    if worker.wait() != 0:
        raise RuntimeError("worker failed")
    return report


CLIENT = b"""
import sys
local, peer, port, repeats, count = sys.argv[1:]
with socket.create_connection((peer, int(port)), timeout=6, source_address=(local, 0)) as sock:
    results = measure(sock, False, int(repeats), int(count))
print(json.dumps(dict(system=platform.platform(), python=platform.python_version(), runs=results)))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("local", "peer"):
        parser.add_argument(name + "_alias")
        parser.add_argument(name, type=ipaddress.IPv4Address)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new result path")
    source = Path(handoff.__file__).read_bytes()
    client = b'__name__ = "handoff_remote"\n' + source + CLIENT
    with open_worker(args.peer_alias, source, "serve", args.peer, args.local, 3, 750) as server:
        port = int(server.stdout.readline())
        with open_worker(args.local_alias, client, args.local, args.peer, port, 3, 750) as initiator:
            first = read_worker(initiator)
        second = read_worker(server)
    runs = first.pop("runs") + second.pop("runs")
    summary = []
    for direction, size in sorted({(r["direction"], r["size"]) for r in runs}):
        samples = [v for r in runs if (r["direction"], r["size"]) == (direction, size)
                   for v in r["samples_ns"]]
        summary.append(dict(direction=direction, size=size, n=len(samples), **handoff.summary(samples)))
    output = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  script_sha256=hashlib.sha256(source).hexdigest(),
                  coordinator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  local_alias=args.local_alias, local_system=first["system"], local_python=first["python"],
                  peer_alias=args.peer_alias, peer=second, tcp_nodelay=True,
                  payload="synthetic bit patterns, exact check before 4-byte reply",
                  verified_rows_including_warmup=sum(r["warmup"] + len(r["samples_ns"]) for r in runs),
                  summary=summary, runs=runs)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(output, f)


if __name__ == "__main__":
    main()
