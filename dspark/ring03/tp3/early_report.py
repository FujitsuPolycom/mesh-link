"""Check second-guess branches against canonical draws and the worker journal."""

from pathlib import Path
import json
import sys
from statistics import mean

from early import cases, propose
from hf_report import identity, selection_checks


def check(r, frames, start):
    (initial,) = r["prefill"]
    ids = initial["emitted"].copy()
    pos = len(r["prompt"])
    assert len(ids) == 1 and initial["position"] == pos
    assert len(r["steps"]) == len(r["offers"])
    previous = initial
    for i, (s, (draft, scores)) in enumerate(zip(r["steps"], r["offers"], strict=True)):
        frame = frames[start + i]
        assert frame[0] == start + i + 1 and sum(frame[1:3]) == pos == s["position"]
        assert frame[2] == (previous["committed"] if i else min(128, pos))
        assert frame[4] == (6 if i else 7) and frame[6] == 1 and frame[3] > 0
        paths = propose(r["variant"], ids[-1], draft, scores)
        assert paths == s["paths"] == [[ids[-1], *p] for p in previous["proposed"]]
        votes = s["choices"]
        assert s["rows"] == len(votes) == 8
        best = (1, 0, votes[:1])
        offset = 0
        for j, path in enumerate(paths):
            shared = 1
            if j and path[1] == paths[0][1]:
                shared = 2
            if votes[offset : offset + shared] == votes[:shared]:
                take = 1
                for t in path[1:]:
                    if votes[offset + take - 1] != t:
                        break
                    take += 1
                best = max(best, (take, -j, votes[offset : offset + take]))
            offset += len(path)
        emitted = best[2][: len(r["ids"]) - len(ids)]
        assert (s["winner"], s["emitted"], s["committed"]) == (
            -best[1],
            emitted,
            len(emitted),
        )
        ids.extend(emitted)
        pos += len(emitted)
        previous = s
    assert ids == r["ids"] and previous["proposed"] == []
    return start + len(r["steps"])


def metrics(group):
    all_steps = [s for r in group for s in r["steps"]]
    second = [
        s
        for s in all_steps
        if len(s["paths"]) > 1 and s["paths"][0][1] == s["paths"][1][1]
    ]

    def speed(rows):
        return sum(len(r["ids"]) - 1 for r in rows) / sum(r["seconds"] for r in rows)

    return dict(
        rounds=len(all_steps),
        tps=speed(group),
        after_first=sum(len(r["ids"]) - 1 for r in group),
        passes=[speed([r for r in group if r["rep"] == j]) for j in (0, 1)],
        second_offers=len(second),
        second_wins=sum(s["winner"] == 1 for s in second),
        fork_wins=sum(bool(s["winner"]) for s in all_steps),
        rpc_ms=mean(s["rpc_ms"] for s in all_steps if "rpc_ms" in s),
    )


def audit(root):
    frames = json.loads((root / "peer.json").read_text())
    expected = []
    for i, (topic, _, n) in enumerate(cases()):
        arms = ["base", "second"] if not i % 2 else ["second", "base"]
        order = [("target", 0)] + [
            (a, j)
            for j in range(2 if i else 1)
            for a in (arms if not j else arms[::-1])
        ]
        expected.extend((topic, n, 8180 + i, variant, rep) for variant, rep in order)
    ranks = []
    for rank in range(3):
        assert (root / f"r{rank}-native.exit").read_text().strip() == "0"
        rows = json.loads((root / f"r{rank}-branch.json").read_text())
        assert [
            (r["topic"], len(r["ids"]), r["seed"], r["variant"], r["rep"]) for r in rows
        ] == expected
        cursor = 0
        for r in rows:
            selection_checks(r)
            if r["variant"] == "target":
                ref = r
                assert len(ref["steps"]) == len(ref["ids"]) - 1
                assert ref["ids"] == ref["prefill"][0]["emitted"] + [
                    s["choices"][0] for s in ref["steps"]
                ]
            else:
                cursor = check(r, frames, cursor)
            assert (
                r["matched"]
                and r["temperature"] == 1
                and ref["prompt"] == r["prompt"]
                and ref["ids"] == r["ids"]
            )
        assert cursor == len(frames)
        if not rank:
            first = rows
        else:
            assert list(map(identity, first)) == list(map(identity, rows))
            assert [r["offers"] for r in rows] == [r["offers"] for r in first]
        ranks.append(
            dict(
                rss_kib=max(r["rss"]["VmRSS"] for r in rows),
                swap_kib=max(r["rss"]["VmSwap"] for r in rows),
                min_free=min(r["free"] for r in rows),
            )
        )
    results = {}
    for name in ("all", "original", "prose", "code", "report", "repair"):
        results[name] = {}
        for arm in ("base", "second"):
            group = [
                r
                for r in first
                if r["topic"] != "warm"
                and r["variant"] == arm
                and (
                    name == "all"
                    or (name == "original" and r["topic"] != "repair")
                    or name == r["topic"]
                )
            ]
            results[name][arm] = metrics(group)
    assert results["all"]["second"]["second_offers"] > 0
    return dict(ranks=ranks, frames=cursor, results=results)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    summary = audit(root)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["ranks"], summary["frames"])
    for topic, group in summary["results"].items():
        print(
            topic,
            [
                (
                    arm,
                    r["rounds"],
                    round(r["tps"], 2),
                    r["second_offers"],
                    r["second_wins"],
                )
                for arm, r in group.items()
            ],
        )
