"""Audit branch selection from saved target decisions, independent of GPU code."""

import json
import statistics as st
from pathlib import Path
from branches import fork_next, split


def identity(r):
    return (
        r["topic"],
        r["rep"],
        r["mode"],
        r["prompt"],
        r["ids"],
        [
            {k: v for k, v in s.items() if k not in {"seconds", "vote_ms", "rpc_ms"}}
            for s in r["prefill"] + r["steps"]
        ],
    )


def check_offer(rec, entry, history, active):
    proposed = entry["proposed"]
    if active and rec["mode"] in ("confidence", "hybrid", "shared"):
        from math import prod

        p = entry["chances"]
        assert len(p) == 10 and all(0 <= x <= 1 for x in p)
        assert p[0] >= p[7] >= p[8] and p[0] + p[7] + p[8] <= 1.00001
        assert len(entry["candidates"]) == 11 and all(
            0 <= t < 129280 for t in entry["candidates"]
        )
        root, second, third = [entry["candidates"][i] for i in (0, 7, 9)]
        assert len({root, second, third}) == 3
        scores = {
            7: sum(prod(p[:k]) for k in range(8)) / 83.59,
            11: (1 + p[0] * (1 + p[1]) + p[7] * (1 + p[9]) + p[8]) / 77.21,
        }
        if rec["mode"] == "hybrid":
            scores[3] = sum(prod(p[:k]) for k in range(4)) / 69.51
        assert proposed == entry["candidates"][: max(scores, key=scores.get)]
        return 5
    action = 4 if active and fork_next(rec["mode"], history) else 0
    assert len(proposed) == (11 if action else 7)
    return action


def check_record(rec):
    events = []
    pos = 0
    ids = []
    for i, s in enumerate(rec["prefill"]):
        assert s["paths"] == [rec["prompt"][pos : pos + 8]]
        assert s["position"] == pos and s["committed"] == len(s["paths"][0])
        pos += s["committed"]
        ids = [s["choices"][s["committed"] - 1]]
        assert ids == s["emitted"]
        drafts = s["proposed"]
        action = check_offer(rec, s, [], pos == len(rec["prompt"]))
        events.append((s["position"], s["committed"], action))
    assert pos == len(rec["prompt"])
    for i, s in enumerate(rec["steps"]):
        branches = len(drafts) == 11
        expected = split(ids[-1], drafts) if branches else [[ids[-1], *drafts]]
        paths = s["paths"]
        assert s["fork"] == branches and paths == expected
        assert (
            len(s["choices"]) == sum(map(len, paths)) == (4 if len(drafts) == 3 else 8)
        )
        assert s["position"] == pos
        best = []
        offset = 0
        for j, p in enumerate(paths):
            c = s["choices"][offset : offset + len(p)]
            k = 0
            if c[0] == s["choices"][0]:
                while k + 1 < len(p) and p[k + 1] == c[k]:
                    k += 1
            best.append((k, -j, c[: k + 1]))
            offset += len(p)
        k, neg_j, out = max(best)
        assert s["winner"] == -neg_j and out == s["emitted"] and s["committed"] == k + 1
        assert s["emitted"][0] == s["choices"][0]
        ids.extend(out)
        drafts = s["proposed"]
        action = check_offer(rec, s, rec["steps"][: i + 1], True)
        events.append((pos, k + 1, action))
        pos += k + 1
    assert ids[: len(rec["ids"])] == rec["ids"] and len(ids) - len(rec["ids"]) < len(
        out
    )
    return events


def summarize(records):
    steps = [s for r in records for s in r["steps"]]
    forks = [s for s in steps if s["fork"]]
    return dict(
        rounds=len(steps),
        short=sum(len(s["choices"]) == 4 for s in steps),
        forks=len(forks),
        wins=[sum(s["winner"] == i for s in forks) for i in (1, 2)],
        extra_matches=sum(s["committed"] - 1 for s in forks if s["winner"]),
        unequal_roots=sum(len({s["choices"][k] for k in (0, 3, 6)}) > 1 for s in forks),
        tps=sum(len(r["ids"]) - 1 for r in records)
        / sum(r["seconds"] for r in records),
        median_step_ms=1000 * st.median(s["seconds"] for s in steps),
        rates=[r["tps"] for r in records],
    )


def audit(folder, scored=False):
    path = Path(folder)
    for rank in range(3):
        assert (path / f"r{rank}-native.exit").read_text().strip() == "0"
        records = json.loads((path / f"r{rank}-branch.json").read_text())
        assert len(records) == (67 if scored else 38)
        if rank == 0:
            ref = records
        else:
            assert list(map(identity, records)) == list(map(identity, ref))
    events = [e for rec in ref for e in check_record(rec)]
    peer = json.loads((path / "peer.json").read_text())
    assert [(i, *e) for i, e in enumerate(events, 1)] == [
        (x[0], x[1], x[2], x[4]) for x in peer
    ]
    modes = (
        ["linear", "adaptive", "confidence", "hybrid"]
        if scored
        else ["linear", "fork", "adaptive"]
    )
    result = {"transactions": len(events)}
    for topic, n in [
        ("story", 80),
        ("list", 104),
        ("code", 80),
        ("summary", 64),
        ("pooled", None),
    ]:
        group = [
            r for r in ref[(3 if scored else 2) :] if n is None or r["topic"] == topic
        ]
        if n:
            assert len({tuple(r["prompt"]) for r in group}) == 1
            assert all(len(r["ids"]) == n for r in group)
            assert sorted((r["rep"], r["mode"]) for r in group) == sorted(
                (i, m) for i in range(len(modes)) for m in modes
            )
        tab = {
            mode: summarize([r for r in group if r["mode"] == mode]) for mode in modes
        }
        tab["unique_sequences"] = len({tuple(r["ids"]) for r in group})
        controls = {
            (r["topic"], r["rep"]): r["ids"] for r in group if r["mode"] == "linear"
        }
        for mode in modes:
            subset = [r for r in group if r["mode"] == mode]
            tab[mode]["matches"] = sum(
                r["ids"] == controls[(r["topic"], r["rep"])] for r in subset
            )
            tab[mode]["delta_pct"] = 100 * (tab[mode]["tps"] / tab["linear"]["tps"] - 1)
        result[topic] = tab
        print(
            topic,
            tab["unique_sequences"],
            [
                (
                    m,
                    round(tab[m]["tps"], 2),
                    tab[m]["rounds"],
                    tab[m]["wins"],
                    tab[m]["unequal_roots"],
                )
                for m in modes
            ],
        )
    (path / "summary.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    import sys

    if "--confidence" in sys.argv:
        audit("confidence-test", True)
    else:
        audit("branch-test")
