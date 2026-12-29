"""Run serialized experiments and retain every request, including warmups."""

import argparse
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from cluster import root, ssh, paths


def bench(mode, topic, tokens, name, out, width=5):
    sp.run(
        [sys.executable, "-B", root / "bench.py", mode, topic, str(tokens), name],
        env={**os.environ, "DSPARK_RESULTS": str(out)},
        check=True,
        stdout=sp.DEVNULL,
    )
    rec = json.loads((out / (name + ".json")).read_text())
    m = rec["metrics"]
    d = m["vllm:spec_decode_num_drafts_total"]
    a = m["vllm:spec_decode_num_accepted_tokens_total"]
    assert d > 0 and m["vllm:spec_decode_num_draft_tokens_total"] == width * d
    assert len(rec["ids"]) == tokens and rec["first_batch"] == 1
    assert not (rec["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    print(name, mode, round(rec["decode_tps"], 2), int(d), int(a), flush=True)


def run(kind, out):
    out.mkdir(parents=True, exist_ok=False)
    width = 7 if kind.startswith("seven") else 5
    if kind == "seven":
        for mode in ("local", "remote"):
            bench(mode, "list", 96, f"warm-{mode}", out, width)
        for i, mode in enumerate(
            ["local", "remote", "remote", "local", "remote", "local", "local", "remote"]
        ):
            bench(mode, "list", 384, f"fixed{i}", out, width)
    elif kind == "seven-mixed":
        for i, mode in enumerate(["local", "remote", "remote", "local"]):
            topics = ["code", "story", "list", "long"]
            for topic in topics if i % 2 == 0 else topics[::-1]:
                bench(mode, topic, 256, f"mix{i}-{topic}", out, width)
    elif kind == "smoke":
        for i, mode in enumerate(["local", "remote", "fast", "ahead", "adaptive"]):
            bench(mode, "list", 96, f"smoke{i}", out)
    elif kind == "fixed":
        orders = [
            ["local", "remote", "fast", "ahead"],
            ["ahead", "fast", "remote", "local"],
            ["fast", "local", "ahead", "remote"],
            ["remote", "ahead", "local", "fast"],
        ]
        for i, order in enumerate(orders):
            for j, mode in enumerate(order):
                bench(mode, "list", 384, f"fixed{i}-{j}", out)
    elif kind == "mixed":
        for i, mode in enumerate(["fast", "adaptive", "adaptive", "fast"]):
            topics = ["code", "story", "long", "list"]
            for topic in topics if i % 2 == 0 else topics[::-1]:
                bench(mode, topic, 192, f"mix{i}-{topic}", out)
    else:
        raise ValueError(kind)
    # Start one more remote request so the previous request's trace flushes.
    bench("remote", "smoke", 24, "flush", out, width)
    sp.run(
        [sys.executable, "-B", root / "cluster.py", "local"],
        check=True,
        stdout=sp.DEVNULL,
    )
    lab = json.loads(paths.read_text())[1]
    trace = ssh(1, f"sudo -n cat {lab}/stats/mesh.csv")
    lines = trace.splitlines()
    start = max(i for i, s in enumerate(lines) if s.startswith("1,"))
    (out / "mesh.csv").write_text("\n".join(lines[start:]) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "kind", choices=["smoke", "fixed", "mixed", "seven", "seven-mixed"]
    )
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    run(args.kind, args.directory)
