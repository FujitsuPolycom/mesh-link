"""Reject mismatched work before comparing paired GPU or live decode timings."""

import json
from pathlib import Path
import statistics as st
import sys

from long_cases import schedule
from long_report import summary, offer
from tail_report import audit_record
from branch_report import identity


def replay(path):
    folder = Path(path)
    ranks = []
    for rank in range(3):
        assert (folder / f"r{rank}-native.exit").read_text().strip() == "0"
        rows = json.loads((folder / f"r{rank}-index-probe.json").read_text())
        assert [x["pos"] for x in rows] == list(range(0, 1764, 8))
        assert all(x["live"] == min(8, 1764 - x["pos"]) for x in rows)
        assert all(x["counts"][0] > 0 and x["counts"][1:3] == [0, 0] for x in rows)
        checks = [r for r in rows if r["times"]]
        assert [r["pos"] for r in checks] == [
            128,
            400,
            504,
            512,
            520,
            576,
            648,
            736,
            784,
            896,
            1016,
            1024,
            1032,
            1152,
            1280,
            1536,
            1728,
            1760,
        ]
        times = {"fast": [], "dense": []}
        changes = []
        for r in checks:
            assert [x[0] for x in r["times"]] == [
                "dense",
                "fast",
                "fast",
                "dense",
                "fast",
                "dense",
                "dense",
                "fast",
            ]
            for method, ms in r["times"]:
                assert ms > 0
                times[method].append(ms)
            changes.append(st.mean(times["dense"][-4:]) - st.mean(times["fast"][-4:]))
        ranks.append(
            dict(
                blocks=len(rows),
                active=sum(r["counts"][0] for r in rows),
                changed=sum(r["counts"][3] for r in rows),
                mean_ms={k: st.mean(v) for k, v in times.items()},
                median_ms={k: st.median(v) for k, v in times.items()},
                saved_ms=st.mean(changes),
                range_ms=[min(changes), max(changes)],
                faster=sum(d > 0 for d in changes),
            )
        )
    (folder / "summary.json").write_text(json.dumps(ranks, indent=2))
    return ranks


def work():
    for topic, _, limit, rep, seed, arms in schedule(canonical=True):
        for arm in arms:
            if arm == "scored":
                continue
            order = "fast dense" if ((arm == "later") != (rep == 1)) else "dense fast"
            for impl in ["fast"] if arm == "target" else order.split():
                yield topic, seed, rep, limit, arm, impl


def phase_ms(r):
    steps = r["steps"]
    vote = sum(s["vote_ms"] for s in steps)
    rpc = sum(s["rpc_ms"] for s in steps)
    other = r["seconds"] * 1000 - vote - rpc
    assert min(vote, rpc, other) > 0
    return dict(verify_and_vote=vote, exchange=rpc, remainder=other)


def audit(folder):
    root = Path(folder)
    stats = []
    for i in range(3):
        assert (root / f"r{i}-native.exit").read_text().strip() == "0"
        rows = json.loads((root / f"r{i}-branch.json").read_text())
        assert [
            (
                r["topic"],
                r["seed"],
                r["rep"],
                len(r["ids"]),
                r["arm"],
                r["implementation"],
            )
            for r in rows
        ] == list(work())
        assert all(r["temperature"] == 1.0 and r["link"] == "roce" for r in rows)
        assert all(
            r["selection_checks"]["calls"] == len(r["steps"]) + len(r["prefill"])
            for r in rows
        )
        assert all(
            r["selection_checks"]["active"] > 0
            and r["selection_checks"]["invalid"] == 0
            and r["selection_checks"]["score_changes"] == 0
            for r in rows
        )
        if not i:
            first = rows
        else:
            assert list(map(identity, first)) == list(map(identity, rows))
        stats.append(
            dict(
                checked=sum(r["selection_checks"]["active"] for r in rows),
                changed=sum(r["selection_checks"]["tied_rows"] for r in rows),
                rss_kib=max(r["rss"]["VmRSS"] for r in rows),
                swap_kib=max(r["rss"]["VmSwap"] for r in rows),
                free_bytes=min(r["free"] for r in rows),
            )
        )
    events = [e for r in first for e in audit_record(r, offer_rule=offer)]
    peer = json.loads((root / "peer.json").read_text())
    assert [(i, *e) for i, e in enumerate(events, 1)] == [
        (s[0], s[1], s[2], s[4]) for s in peer
    ]
    previous = json.loads(
        (root.parent / "canonical-test" / "r0-branch.json").read_text()
    )
    pairs = []
    for r in first:
        same = next(
            p for p in previous if p["seed"] == r["seed"] and p["arm"] == r["arm"]
        )
        assert r["prompt"] == same["prompt"] and r["ids"] == same["ids"], (
            r["seed"],
            r["arm"],
        )
        target = next(
            p for p in first if p["seed"] == r["seed"] and p["arm"] == "target"
        )
        assert r["ids"] == target["ids"]
        if r["implementation"] != "fast" or r["arm"] == "target":
            continue
        dense = next(
            p
            for p in first
            if p["seed"] == r["seed"]
            and p["arm"] == r["arm"]
            and p["implementation"] == "dense"
        )
        assert identity(r) == identity(dense), (r["topic"], r["arm"])
        if r["rep"] >= 0:
            phases = {p["implementation"]: phase_ms(p) for p in (dense, r)}
            saved = {
                k: (v - phases["fast"][k]) / len(r["steps"])
                for k, v in phases["dense"].items()
            }
            pairs.append(
                dict(
                    topic=r["topic"],
                    seed=r["seed"],
                    arm=r["arm"],
                    rounds=len(r["steps"]),
                    dense=dense["tps"],
                    fast=r["tps"],
                    gain_pct=100 * (r["tps"] / dense["tps"] - 1),
                    fast_first=next(
                        p["implementation"]
                        for p in first
                        if p["seed"] == r["seed"] and p["arm"] == r["arm"]
                    )
                    == "fast",
                    mean_ms_saved=saved,
                    faster_rounds=sum(
                        x["seconds"] < y["seconds"]
                        for x, y in zip(r["steps"], dense["steps"], strict=True)
                    ),
                )
            )
    assert len(pairs) == 6
    assert sum(p["fast_first"] for p in pairs) == 3
    groups = {}
    for r in first:
        if r["rep"] < 0 or r["arm"] == "target":
            continue
        impl = r["implementation"]
        for name in ("all", r["topic"], r["arm"], r["topic"] + "." + r["arm"]):
            groups.setdefault(name + "." + impl, []).append(r)
    out = dict(
        ranks=stats,
        exchanges=len(peer),
        pairs=pairs,
        results={k: summary(v) for k, v in groups.items()},
    )
    (root / "summary.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    print("replay:", replay("fast-proof"))
    if "--replay-only" not in sys.argv:
        out = audit("fast-live")
        print("matched", out["exchanges"], "exchanges")
        for k, v in out["results"].items():
            print(
                k,
                round(v["decode_tps"], 2),
                round(v["prefill_tps"], 2),
                round(v["end_to_end_tps"], 2),
            )
