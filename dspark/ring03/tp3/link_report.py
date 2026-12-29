"""Verify identical token decisions before comparing CPU and RoCE control paths."""

from pathlib import Path
import json
import statistics as st
from branch_report import identity, check_record, summarize
from fresh_prompts import TASKS


def audit(folder):
    path = Path(folder)
    for i in range(3):
        assert (path / f"r{i}-native.exit").read_text().strip() == "0"
        assert "decision gather passed" in (path / f"r{i}-native.log").read_text()
        runs = json.loads((path / f"r{i}-branch.json").read_text())
        if i == 0:
            ref = runs
        else:
            assert [r["link"] for r in ref] == [r["link"] for r in runs]
            assert list(map(identity, ref)) == list(map(identity, runs))
    assert len(ref) == 68
    assert len({tuple(r["ids"]) for r in ref[:4]}) == 1
    events = [x for r in ref for x in check_record(r)]
    assert [(i, *e) for i, e in enumerate(events, 1)] == [
        (s[0], s[1], s[2], s[4]) for s in json.loads((path / "peer.json").read_text())
    ]
    result = dict(transactions=len(events))
    measured = ref[4:]
    keys = [
        ("linear", "gloo"),
        ("confidence", "gloo"),
        ("confidence", "roce"),
        ("linear", "roce"),
    ]
    expected = []
    for rep in (0, 1):
        for i, (topic, _) in enumerate(TASKS):
            order = [(j + i) % 4 for j in (0, 1, 3, 2)]
            if rep:
                order.reverse()
            expected.extend((topic, rep, *keys[j]) for j in order)
    assert [(r["topic"], r["rep"], r["mode"], r["link"]) for r in measured] == expected
    assert all(len(r["ids"]) == 64 for r in measured)
    for topic in [n for n, _ in TASKS] + ["pooled"]:
        group = [r for r in measured if topic == "pooled" or r["topic"] == topic]
        if topic != "pooled":
            assert len({tuple(r["prompt"]) for r in group}) == 1
        baseline = {
            (r["topic"], r["rep"]): r
            for r in group
            if (r["mode"], r["link"]) == keys[0]
        }
        matched = {
            (r["topic"], r["rep"], r["mode"]): r for r in group if r["link"] == "gloo"
        }
        tab = {}
        for mode, link in keys:
            name = mode + "_" + link
            subset = [r for r in group if r["mode"] == mode and r["link"] == link]
            scores = summarize(subset)
            scores["output_matches"] = sum(
                r["ids"] == baseline[(r["topic"], r["rep"])]["ids"] for r in subset
            )
            scores["trace_matches"] = sum(
                identity(r) == identity(matched[(r["topic"], r["rep"], mode)])
                for r in subset
            )
            steps = [s for r in subset for s in r["steps"]]
            scores["median_rpc_ms"] = st.median(s["rpc_ms"] for s in steps)
            scores["vote_including_forward_ms"] = st.median(s["vote_ms"] for s in steps)
            scores["pass_tps"] = [
                st.harmonic_mean(r["tps"] for r in subset if r["rep"] == i)
                for i in range(2)
            ]
            tab[name] = scores
        best = tab["confidence_roce"]["tps"]
        tab["transport_pct"] = 100 * (best / tab["confidence_gloo"]["tps"] - 1)
        tab["combined_pct"] = 100 * (best / tab["linear_gloo"]["tps"] - 1)
        result[topic] = tab
        print(
            topic,
            [round(tab["_".join(key)]["tps"], 2) for key in keys],
            round(tab["transport_pct"], 1),
            round(tab["combined_pct"], 1),
            tab["confidence_roce"]["trace_matches"],
        )
    (path / "report.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    audit("link-test")
