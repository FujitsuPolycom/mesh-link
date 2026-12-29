"""Reconstruct each committed prefix and pair outputs by prompt and sampling seed."""

import json
from collections import defaultdict
from pathlib import Path
import sys
from math import prod

from branch_report import identity
from fresh_prompts import TASKS


def expected_offer(r, s):
    # Recompute from the recorded scores without using the live allocator.
    p, ids = s["chances"], s["candidates"]
    reach = [prod(p[:i]) for i in range(1, 8)]
    line = (1 + sum(reach)) / 83.59
    fork = (1 + p[0] * (1 + p[1]) + p[7] * (1 + p[9]) + p[8]) / 77.21
    if fork > line:
        return ids[:11]
    if r["arm"] in ("uncoupled", "confidence"):
        return ids[:7]
    n = max(1, sum(x >= 0.10 for x in reach))
    if r["arm"] == "reinvest" and n <= 5:
        return [ids[:5], ids[7:8]] if n == 5 else [ids[:4], ids[7:9]]
    return ids[:n]


def audit_record(r, *, offer_rule=expected_offer):
    events = []
    pos = 0
    ids = []
    target = r["arm"] == "target"
    offer = candidates = None
    for checking, batch in enumerate((r["prefill"], r["steps"])):
        assert batch
        for s in batch:
            paths, choices = s["paths"], s["choices"]
            assert pos == s["position"] and len(choices) == 8
            assert all(0 <= x < 129280 for x in choices)
            if not checking:
                assert paths == [r["prompt"][pos : pos + 8]]
                count = len(paths[0])
                ids = [choices[count - 1]]
                assert s["emitted"] == ids
            else:
                assert all(p[0] == ids[-1] for p in paths)
                if len(paths) == 1:
                    assert paths[0][1:] == offer
                elif len(paths) == 2 and r["arm"] == "later":
                    assert [p[1:] for p in paths] == offer
                    assert list(map(len, paths)) in ([5, 3], [4, 4])
                    assert paths[0][: len(paths[1]) - 1] == paths[1][:-1]
                elif len(paths) == 2:
                    assert r["arm"] == "reinvest"
                    assert [p[1:] for p in paths] == offer
                    assert list(map(len, paths)) in ([5, 3], [6, 2])
                    assert offer[0] == candidates[: len(offer[0])]
                    assert offer[1] == candidates[7 : 7 + len(offer[1])]
                else:
                    assert [p[1:] for p in paths] == [
                        offer[:2],
                        offer[7:9],
                        offer[9:10],
                    ]
                offset = 0
                best = (1, 0, [choices[0]])
                for j, p in enumerate(paths):
                    c = choices[offset : offset + len(p)]
                    depth = (
                        len(p) - 1
                        if j and r["arm"] == "later" and len(paths) == 2
                        else 1
                    )
                    if c[:depth] == choices[:depth]:
                        k = 0
                        while k + 1 < len(p) and p[k + 1] == c[k]:
                            k += 1
                        best = max(best, (k + 1, -j, c[: k + 1]))
                    offset += len(p)
                count, neg, emitted = best
                assert s["winner"] == -neg and s["emitted"] == emitted
                ids.extend(emitted)
            assert s["committed"] == count
            if not target:
                scored = 6 if r["arm"] in ("later", "scored") else 5
                action = scored if checking or pos + count == len(r["prompt"]) else 0
                events.append((pos, count, action))
            offer = s["proposed"]
            candidates = s.get("candidates")
            if target:
                assert not offer and count == (1 if checking else len(paths[0]))
            elif action:
                assert (len(candidates), len(s["chances"])) == (
                    (12, 12) if action == 6 else (11, 10)
                )
                assert all(0 <= x <= 1 for x in s["chances"])
                assert offer_rule(r, s) == offer
            pos += count
        if not checking:
            assert pos == len(r["prompt"])
    assert ids[: len(r["ids"])] == r["ids"]
    assert len(ids) - len(r["ids"]) < count
    return events


def rate(group):
    return sum(len(r["ids"]) - 1 for r in group) / sum(r["seconds"] for r in group)


def report(rows):
    result = {}
    for temp in (0, 1):
        groups = defaultdict(list)
        for r in rows:
            if r["temperature"] == temp and r["rep"] >= 0:
                groups[r["arm"]].append(r)
        for arm, records in groups.items():
            steps = [s for r in records for s in r["steps"]]
            pairs = [s for s in steps if len(s["paths"]) == 2]
            # Which position would have needed an alternate on the trimmed
            # line? Exclude the last noisy round when the output cap binds.
            eligible = [
                s
                for r in records
                for s in r["steps"][:-1]
                if len(s["paths"]) == 1 and len(s["paths"][0]) <= 6
            ]
            misses = [
                s["committed"] for s in eligible if s["committed"] < len(s["paths"][0])
            ]
            result[f"{temp}.{arm}"] = dict(
                requests=len(records),
                tps=rate(records),
                passes=[
                    rate(part)
                    for i in (0, 1)
                    if (part := [r for r in records if r["rep"] == i])
                ],
                rounds=len(steps),
                tokens_per_round=sum(len(r["ids"]) - 1 for r in records) / len(steps),
                primary_hits=sum(
                    len(s["paths"][0]) > 1 and s["paths"][0][1] == s["choices"][0]
                    for s in steps
                ),
                any_hits=sum(s["committed"] > 1 for s in steps),
                triple_wins=sum(
                    len(s["paths"]) == 3 and s["winner"] > 0 for s in steps
                ),
                pairs=len(pairs),
                alternate_wins=sum(s["winner"] for s in pairs),
                short_lines=len(eligible),
                line_mismatches_by_depth=[misses.count(i) for i in range(1, 6)],
                live_rows=sum(len(p) for s in steps for p in s["paths"]),
                by_topic={
                    topic: rate(part)
                    for topic, _ in TASKS
                    if (part := [r for r in records if r["topic"] == topic])
                },
            )
    return result


def audit(folder):
    root = Path(folder)
    for i in range(3):
        assert (root / f"r{i}-native.exit").read_text().strip() == "0"
        rows = json.loads((root / f"r{i}-branch.json").read_text())
        signatures = [(r["arm"], r["seed"], identity(r)) for r in rows]
        if not i:
            ref = signatures
            first = rows
        else:
            assert signatures == ref
    events = [e for r in first for e in audit_record(r)]
    peer = json.loads((root / "peer.json").read_text())
    assert [(n, *e) for n, e in enumerate(events, 1)] == [
        (s[0], s[1], s[2], s[4]) for s in peer
    ]
    groups = defaultdict(dict)
    for r in first:
        k = (r["topic"], r["rep"], r["seed"])
        assert r["arm"] not in groups[k]
        assert r["temperature"] == float(bool(r["seed"]))
        assert len(r["ids"]) == (24 if r["rep"] < 0 else 64)
        groups[k][r["arm"]] = r
    assert len(groups) == 34 and len(first) == 128
    for rep in range(2):
        for i, (topic, _) in enumerate(TASKS):
            for seed in (0, 1234 + i + 100 * rep):
                expected = {"confidence", "trim", "reinvest"}
                if seed:
                    expected.add("uncoupled")
                if rep == 0 and i % 2 == 0:
                    expected.add("target")
                assert groups[topic, rep, seed].keys() == expected
    diffs = []
    controls = 0
    for key, g in groups.items():
        assert {"confidence", "trim", "reinvest"} <= g.keys()
        baseline = g.get("target", g["confidence"])
        for arm, r in g.items():
            assert r["prompt"] == baseline["prompt"]
            if "target" in g and arm != "target" and key[1] >= 0:
                controls += 1
            if r["ids"] != baseline["ids"]:
                diff = next(
                    i
                    for i, (x, y) in enumerate(zip(r["ids"], baseline["ids"]))
                    if x != y
                )
                diffs.append([*key, arm, baseline["arm"], diff])
    out = dict(
        report=report(first),
        exchanges=len(events),
        differences=diffs,
        control_pairs=controls,
    )
    (root / "summary.json").write_text(json.dumps(out, indent=2))
    for k, v in out["report"].items():
        print(
            k,
            round(v["tps"], 2),
            v["rounds"],
            v["pairs"],
            v["alternate_wins"],
            v["live_rows"],
        )
    print("controls", controls, "differences", diffs, "frames", len(events))


if __name__ == "__main__":
    audit(sys.argv[1] if len(sys.argv) > 1 else "tail-test")
