"""Cross-check one-anchor trees and compare greedy results to linear execution."""

from pathlib import Path
import json
import statistics as st
from branch_report import check_offer, check_record, identity
from fresh_prompts import TASKS


def compact(rec):
    events = []
    pos = 0
    for s in rec["prefill"]:
        assert s["position"] == pos and s["paths"] == [rec["prompt"][pos : pos + 8]]
        n = len(s["paths"][0])
        assert n == s["committed"] and s["emitted"] == [s["choices"][n - 1]]
        ids = s["emitted"][:]
        last = pos + n == len(rec["prompt"])
        if rec["mode"] == "shared":
            act = check_offer(rec, s, [], last)
        else:
            act = 4 if last else 0
        events.append((pos, n, act))
        before = s["proposed"]
        pos += n
    assert pos == len(rec["prompt"])
    for s in rec["steps"]:
        assert s["position"] == pos and len(s["choices"]) == 8
        root = ids[-1]
        if len(before) == 11:
            assert s["fork"]
            assert s["paths"] == [
                [root, *before[:3]],
                [root, *before[7:9]],
                [root, *before[9:]],
            ]
            # For each child, index its parent independently of the runtime.
            nodes = [root, *before[:3], *before[7:]]
            parents = [-1, 0, 1, 2, 0, 4, 0, 6]
            owner = [0, 0, 0, 0, 1, 1, 2, 2]
        else:
            assert (
                len(before) == 7 and not s["fork"] and s["paths"] == [[root, *before]]
            )
            nodes = [root, *before]
            parents = list(range(-1, 7))
            owner = [0] * 8
        i = 0
        answers = []
        while True:
            nxt = s["choices"][i]
            answers.append(nxt)
            children = [j for j in range(1, 8) if parents[j] == i and nodes[j] == nxt]
            if not children:
                break
            assert len(children) == 1
            i = children[0]
        assert (
            s["emitted"] == answers
            and s["winner"] == owner[i]
            and s["committed"] == len(answers)
        )
        ids.extend(answers)
        action = check_offer(rec, s, [], True) if rec["mode"] == "shared" else 4
        events.append((pos, len(answers), action))
        before = s["proposed"]
        pos += len(answers)
    assert rec["ids"] == ids[: len(rec["ids"])] and len(ids) - len(rec["ids"]) < len(
        answers
    )
    return events


def metrics(group):
    steps = [s for rec in group for s in rec["steps"]]
    forks = [s for s in steps if s["fork"]]
    return dict(
        tps=sum(len(r["ids"]) - 1 for r in group) / sum(r["seconds"] for r in group),
        rounds=len(steps),
        forks=len(forks),
        rates=[r["tps"] for r in group],
        median_fork_ms=1000 * st.median(s["seconds"] for s in forks) if forks else None,
        alt_wins=sum(s["winner"] != 0 for s in forks),
        extra_slots_used=sum(
            s["committed"] == 4 or (s["winner"] == 2 and s["committed"] == 3)
            for s in forks
        ),
        alt_even=sum(s["position"] % 2 == 0 and s["winner"] != 0 for s in forks),
        alt_odd=sum(s["position"] % 2 == 1 and s["winner"] != 0 for s in forks),
    )


def audit(folder):
    path = Path(folder)
    for rank in range(3):
        assert (path / f"r{rank}-native.exit").read_text().strip() == "0"
        records = json.loads((path / f"r{rank}-branch.json").read_text())
        if rank == 0:
            ref = records
        else:
            assert list(map(identity, records)) == list(map(identity, ref))
    assert len(ref) == 52
    assert [r["topic"] for r in ref[:4]] == ["powers", "powers", "wrap", "wrap"]
    assert ref[0]["ids"] == ref[1]["ids"] and ref[2]["ids"] == ref[3]["ids"]
    assert len(ref[2]["prompt"]) > 128
    calls = [
        e
        for r in ref
        for e in (
            compact(r) if r["mode"] in ("shared", "always_shared") else check_record(r)
        )
    ]
    peer = json.loads((path / "peer.json").read_text())
    assert [(i, *event) for i, event in enumerate(calls, 1)] == [
        (s[0], s[1], s[2], s[4]) for s in peer
    ]
    rows = ref[4:]
    modes = ("linear", "confidence", "shared")
    order = []
    for rep in range(2):
        for i, (topic, _) in enumerate(TASKS):
            order.extend(
                (rep, topic, m) for m in (modes if (rep + i) % 2 == 0 else modes[::-1])
            )
    assert [(r["rep"], r["topic"], r["mode"]) for r in rows] == order
    result = dict(transactions=len(calls), prefill_control=True)
    for name in [n for n, _ in TASKS] + ["pooled"]:
        group = [r for r in rows if name == "pooled" or r["topic"] == name]
        if name != "pooled":
            assert len({tuple(r["prompt"]) for r in group}) == 1
        assert all(len(r["ids"]) == 64 for r in group)
        base = {
            (r["topic"], r["rep"]): r["ids"] for r in group if r["mode"] == "linear"
        }
        tab = {m: metrics([r for r in group if r["mode"] == m]) for m in modes}
        for mode in modes:
            tab[mode]["matches"] = sum(
                r["ids"] == base[(r["topic"], r["rep"])]
                for r in group
                if r["mode"] == mode
            )
        for mode in modes[:2]:
            tab["vs_" + mode] = 100 * (tab["shared"]["tps"] / tab[mode]["tps"] - 1)
        print(
            name,
            [
                (m, round(tab[m]["tps"], 2), tab[m]["rounds"], tab[m]["matches"])
                for m in modes
            ],
        )
        result[name] = tab
    (path / "report.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    audit("shared-test")
