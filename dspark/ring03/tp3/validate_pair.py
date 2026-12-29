"""Cross-check the paired run with each single-stream control."""

import json
from pathlib import Path
from statistics import median


def check(path):
    records = [json.loads((path / f"r{i}-pair.json").read_text()) for i in range(3)]
    controls = json.loads((path.parent / "replayed/r0-suite.json").read_text())
    assert records[0] == records[1] == records[2]
    peer = json.loads((path / "peer.json").read_text())
    result = {}
    for idx, name in enumerate(("numbers", "lookup"), 1):
        record = records[0][name]
        assert record["ids"] == controls[name]["runs"]["target"]["ids"]
        assert record["prompt_ids"] == controls[name]["prompt_ids"]
        n = record["verified_frames"]
        stream = [r for r in peer if r[-1] == idx]
        assert n > 0 and len(stream) == 2 * n
        assert [r[0] for r in stream] == list(range(1, 2 * n + 1))
        starts = [
            (p, min(8, len(record["prompt_ids"]) - p))
            for p in range(0, len(record["prompt_ids"]), 8)
        ]
        starts.extend((s["position"], s["accepted"] + 1) for s in record["steps"])
        assert len(starts) == n
        assert [tuple(r[1:3]) for r in stream] == starts * 2
        result[name] = dict(
            tokens=len(record["ids"]),
            draft_frames=n,
            matched_proposals=n * 7,
            median_worker_ms=median(r[3] for r in stream[:n]) / 1e6,
        )
        for rank in range(3):
            assert (path / f"r{rank}-native.exit").read_text().strip() == "0"
            assert (
                f"exact draft replay {name} {n}"
                in (path / f"r{rank}-native.log").read_text()
            )
    a, b = [v["draft_frames"] for v in result.values()]
    assert [r[-1] for r in peer[: 2 * min(a, b)]] == [1, 2] * min(a, b)
    assert len(peer) == 2 * (a + b)
    (path / "summary.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    print(check(Path(__file__).resolve().parent / "interleaved"))
