"""Check the unchanged selector on fresh prompts in both run orders."""

from pathlib import Path
from collections import Counter
import json
import statistics
from branch_report import identity, check_record, summarize
from fresh_prompts import TASKS


def audit(path):
    path = Path(path)
    for rank in range(3):
        assert (path / f"r{rank}-native.exit").read_text().strip() == "0"
        data = json.loads((path / f"r{rank}-branch.json").read_text())
        assert len(data) == 3 + 4 * len(TASKS)
        if rank == 0:
            reference = data
        else:
            assert list(map(identity, data)) == list(map(identity, reference))
    peer = json.loads((path / "peer.json").read_text())
    calls = [event for r in reference for event in check_record(r)]
    assert [(i, *e) for i, e in enumerate(calls, 1)] == [
        (r[0], r[1], r[2], r[4]) for r in peer
    ]
    records = reference[3:]
    names = [n for n, _ in TASKS]
    assert len(names) == len(set(names))
    order = []
    for rep in (0, 1):
        for i, topic in enumerate(names):
            pair = ["linear", "confidence"]
            if (rep + i) % 2:
                pair.reverse()
            order.extend((rep, topic, m) for m in pair)
    assert [(r["rep"], r["topic"], r["mode"]) for r in records] == order
    assert all(
        len(r["ids"]) == 64 and all(len(s["choices"]) == 8 for s in r["steps"])
        for r in records
    )
    result = dict(transactions=len(calls))
    for name in names + ["pooled"]:
        sub = [r for r in records if name == "pooled" or r["topic"] == name]
        if name != "pooled":
            assert len({tuple(r["prompt"]) for r in sub}) == 1
        baseline = {
            (r["topic"], r["rep"]): r["ids"] for r in sub if r["mode"] == "linear"
        }
        tab = {
            mode: summarize([r for r in sub if r["mode"] == mode])
            for mode in ["linear", "confidence"]
        }
        other = [r for r in sub if r["mode"] == "confidence"]
        tab["first_difference"] = [
            next(
                (
                    j
                    for j, (x, y) in enumerate(
                        zip(baseline[(r["topic"], r["rep"])], r["ids"], strict=True)
                    )
                    if x != y
                ),
                None,
            )
            for r in other
        ]
        tab["delta_pct"] = 100 * (tab["confidence"]["tps"] / tab["linear"]["tps"] - 1)
        result[name] = tab
        print(
            name,
            round(tab["linear"]["tps"], 2),
            round(tab["confidence"]["tps"], 2),
            round(tab["delta_pct"], 2),
            sum(x is None for x in tab["first_difference"]),
            tab["confidence"]["forks"],
            sum(tab["confidence"]["wins"]),
        )
    result["peer_median_ms"] = {
        str(a): statistics.median(x[3] / 1e6 for x in peer if x[4] == a) for a in (0, 5)
    }
    decisions = Counter()
    for r in records:
        if r["mode"] != "confidence":
            continue
        prev = r["prefill"][-1]
        for step in r["steps"]:
            bucket = "fork" if step["fork"] else "linear"
            decisions[bucket] += 1
            decisions[bucket + "_miss"] += step["choices"][0] != prev["proposed"][0]
            prev = step
    result["decisions"] = dict(decisions)
    (path / "summary.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    audit("heldout-test")
