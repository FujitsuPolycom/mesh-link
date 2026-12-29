"""Verify a saved handoff run and estimate the exposed cost of one boundary."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import handoff


def analyze(data, rate, retain):
    runs = data["runs"]
    expected = list(handoff.cases(max(r["trial"] for r in runs),
                                  max(len(r["samples_ns"]) for r in runs)))
    actual = [(r["trial"] - 1, r["direction"] == "peer->local", r["size"],
               r["warmup"], len(r["samples_ns"])) for r in runs]
    if sorted(actual) != sorted(expected) or sum(w+n for _, _, _, w, n in expected) != data["verified_rows_including_warmup"]:
        raise ValueError("incomplete trials")
    raw = Path(handoff.__file__).read_bytes()
    hashes = {
        hashlib.sha256(raw).hexdigest(),
        hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest(),
        hashlib.sha256(raw + b"\r\n").hexdigest(),
    }
    if data["script_sha256"] not in hashes:
        raise ValueError("runner differs from recorded source")
    budget = (1/retain - 1)*1e6/rate
    print(f"{rate:g} tok/s at {retain:.1%} retention allows {budget:.1f} extra us/output token")
    print("direction    bytes    n    p50    p95    p99   mean(us)  tok/s(1 output)  required outputs/block")
    for entry in data["summary"]:
        group = [r for r in runs if (r["direction"], r["size"]) == (entry["direction"], entry["size"])]
        values = [v for r in group for v in r["samples_ns"]]
        stats = handoff.summary(values)
        if len(values) != entry["n"] or min(values) <= 0 or any(entry[k] != v for k,v in stats.items()):
            raise ValueError("invalid summary")
        avg = fmean(values)/1000
        print(f"{entry['direction']:12} {entry['size']:7} {len(values):5} "
              f"{stats['p50_us']:6.1f} {stats['p95_us']:6.1f} {stats['p99_us']:6.1f} "
              f"{avg:8.1f} {1e6/(1e6/rate+avg):12.1f} {avg/budget:14.3f} (ceil {math.ceil(avg/budget)})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--rate", type=float, default=400)
    parser.add_argument("--retain", type=float, default=0.9)
    args = parser.parse_args()
    if not 0 < args.rate < math.inf or not 0 < args.retain < 1:
        parser.error("rate must be positive and finite, retention strictly between 0 and 1")
    analyze(json.loads(args.path.read_text(encoding="utf-8")), args.rate, args.retain)
