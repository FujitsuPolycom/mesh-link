"""Measure lossless stage handoffs over a private TCP link. Python 3.10+, standard library."""
import argparse
import datetime
import hashlib
import ipaddress
import json
import math
import platform
import socket
import struct
import subprocess
import time
from contextlib import closing
from pathlib import Path


def receive(sock, buf):
    offset = 0
    while offset < len(buf):
        count = sock.recv_into(buf[offset:])
        if not count:
            raise EOFError(f"peer closed after {offset}/{len(buf)} bytes")
        offset += count


def percentile(values, p):
    return sorted(values)[math.ceil(len(values) * p / 100) - 1]


def summary(samples):
    return {f"p{p}_us": percentile(samples, p) / 1000 for p in (50, 95, 99)}


def cases(repeats, count):
    # Vary order to avoid always measuring the same direction or size first.
    for trial in range(repeats):
        sizes = [4, 8192, 16384, 32768, 65536, 1048576]
        for reverse in (False, True) if trial % 2 == 0 else (True, False):
            for size in sizes if trial % 2 == 0 else reversed(sizes):
                n = min(count, max(32, (24 << 20) // size))
                yield trial, reverse, size, min(100, max(4, n // 10)), n


def messages(trial, reverse, size, total):
    # Every row is distinct. Raw BF16 storage can contain any 16-bit pattern.
    # Build both reference and wire data before the timed region.
    seed = struct.pack("!I?I", trial, reverse, size)
    return [(hashlib.shake_256(seed + struct.pack("!I", i)).digest(size),
             struct.pack("!I", i)) for i in range(total)]


def exchange(sock, sender, frames, warmup):
    buf = bytearray(4 if sender else len(frames[0][0]))
    view = memoryview(buf)
    samples = []
    for i, (data, token) in enumerate(frames):
        if sender:
            start = time.perf_counter_ns()
            sock.sendall(data)
            receive(sock, view)
            elapsed = time.perf_counter_ns() - start
            if buf != token:
                raise ValueError(f"bad token reply at row {i}")
            if i >= warmup:
                samples.append(elapsed)
        else:
            receive(sock, view)
            if buf != data:
                raise ValueError(f"activation mismatch at row {i}")
            sock.sendall(token)
    return samples


def measure(sock, server, repeats, count):
    sock.settimeout(15)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    results = []
    for trial, reverse, size, warmup, n in cases(repeats, count):
        frames = messages(trial, reverse, size, warmup + n)
        sock.sendall(b"R")
        if sock.recv(1) != b"R":
            raise ValueError("missing ready marker")
        samples = exchange(sock, server == reverse, frames, warmup)
        del frames
        if samples:
            row = dict(trial=trial + 1, direction="peer->local" if reverse else "local->peer",
                       size=size, warmup=warmup, samples_ns=samples, **summary(samples))
            results.append(row)
    return results


def serve(bind, allowed, repeats, count):
    with socket.socket() as listener:
        listener.bind((bind, 0))
        listener.settimeout(15)
        listener.listen(1)
        print(listener.getsockname()[1], flush=True)
        sock, addr = listener.accept()
    with closing(sock):
        if addr[0] != allowed:
            raise PermissionError("unexpected source address")
        results = measure(sock, True, repeats, count)
    print(json.dumps(dict(system=platform.platform(), python=platform.python_version(), runs=results)))


def run(args):
    script = Path(__file__).read_bytes()
    # Only the worker source and out-of-band results go through SSH.
    command = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=6", "--", args.ssh,
               "python3", "-", "serve", str(args.peer), str(args.local),
               str(args.repeats), str(args.count)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        worker.stdin.write(script)
        worker.stdin.close()
        port = int(worker.stdout.readline())
        with socket.create_connection((str(args.peer), port), timeout=6,
                                      source_address=(str(args.local), 0)) as sock:
            results = measure(sock, False, args.repeats, args.count)
        report = json.load(worker.stdout)
        if worker.wait() != 0:
            raise RuntimeError("worker failed")
    results.extend(report.pop("runs"))
    expected = list(cases(args.repeats, args.count))
    if len(results) != len(expected) or sum(len(x["samples_ns"]) for x in results) != sum(c[-1] for c in expected):
        raise ValueError("incomplete trial matrix")
    combined = []
    for direction, size in sorted({(r["direction"], r["size"]) for r in results}):
        rows = [r for r in results if r["direction"] == direction and r["size"] == size]
        samples = [t for r in rows for t in r["samples_ns"]]
        stats = summary(samples)
        combined.append(dict(direction=direction, size=size, n=len(samples), **stats))
        print(f"{direction:12} {size:8} B {len(samples):5} samples  "
              f"p50/p95/p99 us  {stats['p50_us']:.1f} / {stats['p95_us']:.1f} / {stats['p99_us']:.1f}")
    output = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  script_sha256=hashlib.sha256(script).hexdigest(), local_system=platform.platform(),
                  local_python=platform.python_version(), peer=report, peer_alias=args.ssh,
                  payload="synthetic bit patterns, exact check before 4-byte reply",
                  tcp_nodelay=True, verified_rows_including_warmup=sum(c[-1]+c[-2] for c in expected),
                  summary=combined, runs=results)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(output, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    worker = commands.add_parser("serve")
    worker.add_argument("bind", type=ipaddress.IPv4Address)
    worker.add_argument("allowed", type=ipaddress.IPv4Address)
    worker.add_argument("repeats", type=int)
    worker.add_argument("count", type=int)
    client = commands.add_parser("run")
    client.add_argument("ssh", help="SSH alias for the Linux peer")
    client.add_argument("local", type=ipaddress.IPv4Address)
    client.add_argument("peer", type=ipaddress.IPv4Address)
    client.add_argument("--out", type=Path, required=True)
    client.add_argument("--repeats", type=int, default=3)
    client.add_argument("--count", type=int, default=2000)
    args = parser.parse_args()
    if not (1 <= args.repeats <= 20 and 1 <= args.count <= 50000):
        parser.error("use 1..20 repeats and 1..50000 samples")
    if args.mode == "serve":
        serve(str(args.bind), str(args.allowed), args.repeats, args.count)
    else:
        if args.out.exists():
            parser.error("choose a fresh output path")
        run(args)
