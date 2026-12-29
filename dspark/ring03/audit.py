"""Check the matched workload, internal consistency of the peer trace and verifier counters."""

import json
import statistics
from pathlib import Path

root = Path(__file__).resolve().parent


def read(name):
    return json.loads((root / name).read_text())


def audit():
    trials = [read(f"fixed-{i}.json") for i in range(6)]
    assert [t["mode"] for t in trials] == [
        "local",
        "remote",
        "remote",
        "local",
        "local",
        "remote",
    ]
    assert len({tuple(t["ids"]) for t in trials}) == 1
    for t in trials:
        assert t["topic"] == "list" and len(t["ids"]) == 384 and t["first_batch"] == 1
        assert (
            t["usage"]["prompt_tokens"] == 33
            and t["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        )
        expected = {"drafts": 64, "draft_tokens": 320, "accepted_tokens": 320}
        for key, value in expected.items():
            assert t["metrics"][f"vllm:spec_decode_num_{key}_total"] == value
    steps = read("steps.json")
    assert len(steps) == 1078
    assert all(
        s[0] == i and 1 <= s[2] <= 128 and s[3] > 0 for i, s in enumerate(steps, 1)
    )
    assert sum(s[1] == 0 or s[2] == 128 for s in steps) == 14
    for last, s in zip(steps, steps[1:]):
        assert s[1] == 0 or s[2] == 128 or s[1] == last[1] + last[2]
    for i in range(3):
        chunk = steps[880 + i * 66 : 880 + (i + 1) * 66]
        assert [(x[1], x[2]) for x in chunk] == [(0, 33)] + [
            (33 + 6 * j, 6) for j in range(65)
        ]
    for mode in ("local", "remote"):
        rates = [r["decode_tps"] for r in trials if r["mode"] == mode]
        print(
            mode,
            "pooled",
            statistics.harmonic_mean(rates),
            "range",
            min(rates),
            max(rates),
        )
    print(
        "worker median ms",
        statistics.median(s[3] for s in steps[-198:] if s[2] == 6) / 1e6,
    )


if __name__ == "__main__":
    audit()
