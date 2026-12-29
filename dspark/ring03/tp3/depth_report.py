"""Recompute verification depth results and check the completed work on all ranks."""

import json
import statistics
import sys
from pathlib import Path
from policy import Depth


def signature(r):
    return (
        r["topic"],
        r["mode"],
        r["repeat"],
        r["prompt"],
        r["ids"],
        [
            (
                s["inputs"],
                s["emitted"],
                s["rows"],
                s["position"],
                s["committed"],
                s["prefill"],
            )
            for s in r["steps"]
        ],
    )


def summarize(rows):
    steps = [s for r in rows for s in r["steps"] if not s["prefill"]]
    n = sum(len(r["ids"]) - 1 for r in rows)
    d = sum(r["decode_seconds"] for r in rows)
    return dict(
        decode_tps=n / d,
        decode_seconds=d,
        generated=n + len(rows),
        rounds=len(steps),
        rows=sum(s["rows"] for s in steps),
        short=sum(s["rows"] == 4 for s in steps),
        accepted=sum(s["committed"] - 1 for s in steps),
        offered=sum(s["rows"] - 1 for s in steps),
        rates=[round(r["decode_tps"], 3) for r in rows],
        median_ms={
            key: statistics.median(s[key] for s in steps)
            for key in (
                "stage_ms",
                "verifier_ms",
                "total_ms",
                "rpc_ms",
                "commit_project_ms",
            )
        },
    )


def audit(folder):
    path = Path(folder)
    workers = json.loads((path / "peer.json").read_text())
    timings = []
    for rank in range(3):
        assert (path / f"r{rank}-native.exit").read_text().strip() == "0"
        data = json.loads((path / f"r{rank}-depth.json").read_text())
        assert len(data) == 39
        if rank == 0:
            reference = data
        else:
            assert list(map(signature, data)) == list(map(signature, reference))
        timings.append(summarize(data[3:])["decode_tps"])
    events = []
    modes = ("full", "short", "adaptive")
    for rec in reference:
        policy = Depth(rec["mode"])
        pos = 0
        generated = []
        legacy = None
        for s in rec["steps"]:
            assert s["position"] == pos and s["total_ms"] > 0 and s["verifier_ms"] > 0
            n = s["committed"]
            events.append((len(events) + 1, pos, n))
            if s["prefill"]:
                assert s["inputs"] == rec["prompt"][pos : pos + 8] and n == len(
                    s["inputs"]
                )
                assert s["rows"] == 8
                # The first recording shared the last prefill output list with
                # the accumulated answer. Validate its entire contents below.
                if len(s["emitted"]) > 1:
                    assert pos + n == len(rec["prompt"])
                    legacy = s["emitted"]
                generated = s["emitted"][:1]
            else:
                assert s["rows"] == len(s["inputs"]) == policy.choose() + 1
                assert s["inputs"][0] == generated[-1]
                assert s["inputs"][1:n] == s["emitted"][:-1] and len(s["emitted"]) == n
                if n < s["rows"]:
                    assert s["inputs"][n] != s["emitted"][-1]
                policy.observe(s["rows"] - 1, n - 1)
                generated.extend(s["emitted"])
            pos += n
        if legacy is not None:
            assert legacy == generated
        assert generated[: len(rec["ids"])] == rec["ids"]
        assert len(rec["ids"]) <= len(generated) < len(rec["ids"]) + 8
    assert events == [tuple(r[:3]) for r in workers]
    result = dict(transactions=len(events), rank_tps=timings)
    trials = reference[3:]
    for topic, count in [
        ("story", 80),
        ("list", 144),
        ("code", 96),
        ("summary", 64),
        ("pooled", None),
    ]:
        rows = [r for r in trials if topic == "pooled" or r["topic"] == topic]
        if count:
            assert len({tuple(r["prompt"]) for r in rows}) == 1
            assert all(len(r["ids"]) == count for r in rows)
            assert sorted((r["mode"], r["repeat"]) for r in rows) == sorted(
                (m, i) for i in range(3) for m in modes
            )
        report = {m: summarize([r for r in rows if r["mode"] == m]) for m in modes}
        report["repeat_only"] = {
            m: summarize([r for r in rows if r["mode"] == m and r["repeat"] > 0])[
                "decode_tps"
            ]
            for m in modes
        }
        report["unique_sequences"] = len({tuple(r["ids"]) for r in rows})
        report["adaptive_pct"] = 100 * (
            report["adaptive"]["decode_tps"] / report["full"]["decode_tps"] - 1
        )
        result[topic] = report
        print(
            topic,
            [
                (
                    m,
                    round(report[m]["decode_tps"], 2),
                    report[m]["short"],
                    report[m]["rounds"],
                )
                for m in modes
            ],
            round(report["adaptive_pct"], 2),
            report["unique_sequences"],
        )
    (path / "report.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    audit(sys.argv[1])
