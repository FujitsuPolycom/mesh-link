"""Verify every rank, remote proposal and feedback position in an eager TP3 run."""

import json
from pathlib import Path
import sys


def check(folder):
    path = Path(folder)
    all_runs = [json.loads((path / f"r{r}-actual.json").read_text()) for r in range(3)]
    first = all_runs[0]
    for rank, rec in enumerate(all_runs):
        assert (path / f"r{rank}-native.exit").read_text().strip() == "0"
        assert rec["prompt_ids"] == first["prompt_ids"]
        for kind, run in rec["runs"].items():
            assert run["steps"] == first["runs"][kind]["steps"]
            assert run["ids"] == first["runs"][kind]["ids"]
            assert run["text"].startswith(" 8, 16, 32, 64, 128, 256, 512"), run["text"]
            ids = [run["first"]]
            for step in run["steps"]:
                assert step["anchor"] == ids[-1]
                assert step["position"] == len(rec["prompt_ids"]) + len(ids) - 1
                k = step["accepted"]
                assert len(step["offered"]) == (7 if kind == "remote" else 0)
                assert 0 <= k <= len(step["offered"]) and len(step["emitted"]) == k + 1
                assert step["emitted"][:k] == step["offered"][:k]
                if k < len(step["offered"]):
                    assert step["emitted"][k] != step["offered"][k]
                ids.extend(step["emitted"])
            assert len(run["ids"]) == 32 and run["ids"] == ids[:32]
    calls = json.loads((path / "peer.json").read_text())
    steps = first["runs"]["remote"]["steps"]
    updates = [
        (p, min(8, len(first["prompt_ids"]) - p))
        for p in range(0, len(first["prompt_ids"]), 8)
    ]
    updates.extend((s["position"], len(s["emitted"])) for s in steps)
    assert [(s[0], s[1], s[2]) for s in calls] == [
        (i, p, n) for i, (p, n) in enumerate(updates, 1)
    ]
    remote = first["runs"]["remote"]["ids"]
    control = first["runs"]["target"]["ids"]
    diff = next(
        (
            i
            for i, pair in enumerate(zip(remote, control, strict=True))
            if pair[0] != pair[1]
        ),
        None,
    )
    return dict(
        accepted=sum(s["accepted"] for s in steps),
        offered=7 * len(steps),
        rounds=len(steps),
        transactions=len(calls),
        first_difference=diff,
    )


if __name__ == "__main__":
    print(check(sys.argv[1]))
