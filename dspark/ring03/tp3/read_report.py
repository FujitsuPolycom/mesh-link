"""Recompute the effects of requesting reads before the blocking staging loop."""

from pathlib import Path
import json
import statistics as st
import sys
from depth_report import signature, summarize
from policy import Depth


def audit(path):
    path = Path(path)
    trace = []
    for i in range(3):
        assert (path / f"r{i}-native.exit").read_text().strip() == "0"
        rows = json.loads((path / f"r{i}-reads.json").read_text())
        assert len(rows) == 40
        if i == 0:
            reference = rows
        for a, b in zip(reference, rows, strict=True):
            assert signature(dict(a, repeat=a["stage"])) == signature(
                dict(b, repeat=b["stage"])
            )
            assert [x["prefetch"] for x in a["steps"]] == [
                x["prefetch"] for x in b["steps"]
            ]
    for r in reference:
        pos = 0
        d = Depth(r["mode"])
        output = []
        for s in r["steps"]:
            assert s["position"] == pos
            count = s["committed"]
            if r["stage"] in ("hinted", "unhinted", "adaptive"):
                assert s["prefetch"] == (r["stage"] != "unhinted")
            if s["prefill"]:
                assert r["prompt"][pos : pos + 8] == s["inputs"] and count == len(
                    s["inputs"]
                )
                output = s["emitted"].copy()
            else:
                assert s["rows"] == d.choose() + 1 and s["inputs"][0] == output[-1]
                d.observe(s["rows"] - 1, count - 1)
                assert s["emitted"][:-1] == s["inputs"][1:count]
                if count < s["rows"]:
                    assert s["emitted"][-1] != s["inputs"][count]
                output += s["emitted"]
            trace.append((pos, count))
            pos += count
        assert len(r["ids"]) == 48 and r["ids"] == output[:48]
    peer = json.loads((path / "peer.json").read_text())
    assert all(s[0] == i for i, s in enumerate(peer, 1))
    assert [(r[1], r[2]) for r in peer[-len(trace) :]] == trace
    summary = {"transactions": len(peer), "timed": len(trace)}
    pairs = []

    def get(i, k):
        hits = [r for r in reference if r["topic"] == i and r["stage"] == k]
        assert len(hits) == 1
        return hits[0]

    changes = []
    for i in range(8):
        a, b, c, d = [get(i, k) for k in ("first", "swapped", "unhinted", "hinted")]
        assert (
            a["prompt"]
            == b["prompt"]
            == c["prompt"]
            == d["prompt"]
            == get(i, "adaptive")["prompt"]
        )
        if not a["ids"] == b["ids"] == c["ids"] == d["ids"]:
            changes.append(i)
        for x, y in zip(a["steps"], b["steps"]):
            if x["position"] != y["position"] or x["inputs"] != y["inputs"]:
                break
            assert x["prefetch"] != y["prefetch"]
            if not x["prefill"]:
                pairs.append((x, y))
    assert pairs and {x["prefetch"] for x, _ in pairs} == {True, False}
    summary["changed_full_width_topics"] = changes
    summary["first_touch"] = {}
    for enabled in (True, False):
        matched = [(a, b) for a, b in pairs if a["prefetch"] == enabled]
        summary["first_touch"][str(enabled)] = dict(
            count=len(matched),
            median_ms={
                k: [st.median(pair[i][k] for pair in matched) for i in (0, 1)]
                for k in ("stage_ms", "total_ms", "verifier_ms")
            },
        )
    for stage in ("first", "swapped", "hinted", "unhinted", "adaptive"):
        summary[stage] = summarize([get(i, stage) for i in range(8)])
    summary["adaptive_differences"] = [
        i for i in range(8) if get(i, "hinted")["ids"] != get(i, "adaptive")["ids"]
    ]
    print(summary["first_touch"])
    print(
        "full width changes",
        changes,
        "adaptive differences",
        summary["adaptive_differences"],
    )
    print(
        [
            (k, round(summary[k]["decode_tps"], 3))
            for k in ("first", "swapped", "unhinted", "hinted", "adaptive")
        ]
    )
    (path / "report.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    audit(sys.argv[1])
