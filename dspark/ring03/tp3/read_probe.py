"""Randomized first-touch and repeated Engram reads on the actual 1214 files."""

import json
import os
from pathlib import Path
import random
import statistics as st
import time

ROOT = Path(
    "/var/tmp/checkpoints/deepseek-ai--DeepSeek-V4.1-Flash-1214/8108c1f477ea07125394e8be834696f6f9b13cfe"
)


def sources():
    index = json.loads((ROOT / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    result = []
    for layer in (1, 14):
        group = []
        for field, width in (("weight", 256), ("scale", 8)):
            key = f"layers.{layer}.engram.embed.{field}"
            path = (ROOT / index[key]).resolve(strict=True)
            assert path.is_relative_to(ROOT)
            with path.open("rb") as f:
                size = int.from_bytes(f.read(8), "little")
                t = json.loads(f.read(size))[key]
                rows, cols = t["shape"]
                assert cols == width
                start = 8 + size + t["data_offsets"][0]
                group.append((os.open(path, os.O_RDONLY), start, width, rows))
        assert group[0][-1] == group[1][-1]
        result.append(group)
    return result


def fetch(ops, hints):
    if hints:
        for fd, offset, width in ops:
            os.posix_fadvise(fd, offset, width, os.POSIX_FADV_WILLNEED)
    return [os.pread(fd, width, offset) for fd, offset, width in ops]


def test():
    rng = random.Random(1214)
    groups = sources()
    trials = []
    for width in (4, 8):
        order = [False, True, True, False] * 10
        for hint in order:
            ops = []
            for group in groups:
                indices = rng.sample(range(group[0][-1]), width * 8)
                ops.extend(
                    (fd, base + i * size, size)
                    for fd, base, size, _ in group
                    for i in indices
                )
            t = time.perf_counter_ns()
            first = fetch(ops, hint)
            cold = (time.perf_counter_ns() - t) / 1e6
            assert all(len(x) == op[2] for x, op in zip(first, ops, strict=True))
            warm = {}
            for flag in [not hint, hint]:
                start = time.perf_counter_ns()
                follow = fetch(ops, flag)
                warm[str(int(flag))] = (time.perf_counter_ns() - start) / 1e6
                assert follow == first
            trials.append(dict(rows=width, hints=hint, initial_ms=cold, warm_ms=warm))
    for group in groups:
        for fd, *_ in group:
            os.close(fd)
    for width in (4, 8):
        for flag in (False, True):
            cases = [row for row in trials if row["rows"] == width]
            print(
                width,
                flag,
                st.median(r["initial_ms"] for r in cases if r["hints"] == flag),
                st.median(r["warm_ms"][str(int(flag))] for r in cases),
            )
    Path("read_probe.json").write_text(json.dumps(trials, indent=2))


if __name__ == "__main__":
    test()
