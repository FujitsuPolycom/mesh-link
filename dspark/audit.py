"""Recompute timing summaries from saved results without using either GPU."""

import json
import math
from pathlib import Path
from statistics import median, mean
import sys

root = Path(__file__).resolve().parent


def check(gpu, link):
    assert len(gpu["ids"]) == 1 and len(gpu["ids"][0]) == 7
    assert all(0 <= i < 129280 for i in gpu["ids"][0])
    assert len(gpu["probability_mass"][0]) == 7
    assert all(abs(x - 1) < 2e-5 for x in gpu["probability_mass"][0])
    assert 0 < gpu["changed_logits"] <= 7 * 129280
    assert {"project", "commit", "draft", "markov", "combined"} <= gpu["timing"].keys()
    for name, run in gpu["timing"].items():
        assert run["repeats"] == 30 and len(run["group_ms"]) == 21
        assert min(run["group_ms"]) > 0 and median(run["group_ms"]) == run["median_ms"]
        print(f"{name:12} GPU {run['median_ms']:.4f} ms")
    assert (
        link["request_bytes"] == 3 * 1536 * 2 + 16 and link["response_bytes"] == 7 * 8
    )
    assert link["warmup_per_group"] == 30
    lookup = "lookup" in link
    if lookup:
        assert (link["lookup_request_bytes"], link["lookup_reply_bytes"]) == (84, 80)
    modes = [0, 1, 1, 0] + ([2, 2] if lookup else [])
    assert [x["mode"] for x in link["runs"]] == modes
    for mode, name in enumerate(["transfer", "draft"] + (["lookup"] if lookup else [])):
        groups = [x["ns"] for x in link["runs"] if x["mode"] == mode]
        assert len(groups) == 2 and all(len(g) == 300 and min(g) > 0 for g in groups)
        ms = sorted(x / 1e6 for g in groups for x in g)
        for key, t in (
            ("median_ms", median(ms)),
            ("mean_ms", mean(ms)),
            ("p95_ms", ms[math.ceil(0.95 * len(ms)) - 1]),
        ):
            assert link[name][key] == t
        print(
            f"{name:12} LAN median {median(ms):.4f} ms, p95 {link[name]['p95_ms']:.4f} ms"
        )
    print(
        f"Gap vs historical 2.584 ms budget {link['draft']['median_ms'] - 2.584:+.4f} ms before rejection"
    )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python audit.py gpu.json link.json")
    check(*(json.loads((root / name).read_text()) for name in sys.argv[1:]))
