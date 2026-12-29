"""Check three-rank agreement, verifier decisions and every worker transaction."""

import sys
from pathlib import Path
import json


def check(folder):
    folder = Path(folder)
    ranks = [json.loads((folder / f"r{i}-suite.json").read_text()) for i in range(3)]
    for rank in range(3):
        assert (folder / f"r{rank}-native.exit").read_text().strip() == "0"
    peer = json.loads((folder / "peer.json").read_text())
    traces = []
    reports = {}
    assert list(ranks[0]) == ["powers", "numbers", "lookup", "restart"]
    for name, req in ranks[0].items():
        inputs = req["prompt_ids"]
        both = req["runs"]
        assert set(both) == {"remote", "target"}
        traces.extend(
            (pos, min(8, len(inputs) - pos)) for pos in range(0, len(inputs), 8)
        )
        for mode, run in both.items():
            for rank in ranks:
                assert rank[name]["prompt_ids"] == inputs
                same = rank[name]["runs"][mode]
                assert all(same[k] == run[k] for k in ("ids", "first", "steps", "text"))
            stream = [run["first"]]
            for step in run["steps"]:
                assert (
                    step["anchor"] == stream[-1]
                    and step["position"] == len(inputs) + len(stream) - 1
                )
                offered = step["offered"]
                accepted = step["accepted"]
                emitted = step["emitted"]
                assert len(offered) == (7 if mode == "remote" else 0)
                assert 0 <= accepted <= len(offered) and len(emitted) == 1 + accepted
                assert offered[:accepted] == emitted[:accepted]
                if accepted < len(offered):
                    assert offered[accepted] != emitted[-1]
                if mode == "remote":
                    traces.append((step["position"], len(emitted)))
                stream.extend(emitted)
            assert stream[: len(run["ids"])] == run["ids"]
            assert (
                len(run["ids"])
                == dict(powers=32, numbers=144, lookup=16, restart=32)[name]
            )
        remote = both["remote"]
        control = both["target"]
        diff = next(
            (
                i
                for i, (a, b) in enumerate(
                    zip(remote["ids"], control["ids"], strict=True)
                )
                if a != b
            ),
            None,
        )
        reports[name] = dict(
            prompt=len(inputs),
            generated=len(remote["ids"]),
            rounds=len(remote["steps"]),
            accepted=sum(s["accepted"] for s in remote["steps"]),
            first_difference=diff,
            remote_seconds=remote["seconds"],
            target_seconds=control["seconds"],
            text=remote["text"],
            control_text=control["text"],
        )
    assert len(traces) == len(peer)
    assert [(i, t[0], t[1]) for i, t in enumerate(traces, 1)] == [
        tuple(s[:3]) for s in peer
    ]
    report = dict(
        requests=reports,
        transactions=len(traces),
        remote_restart_equal=ranks[0]["powers"]["runs"]["remote"]["ids"]
        == ranks[0]["restart"]["runs"]["remote"]["ids"],
    )
    (folder / "summary.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(check(sys.argv[1]))
