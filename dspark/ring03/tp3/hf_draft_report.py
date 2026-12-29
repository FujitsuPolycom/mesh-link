"""Pair worker latency with correctly verified output at temperature one."""

import json
from pathlib import Path
from math import ceil
import statistics as st
import sys

from hf_report import check, identity, selection_checks
from draft_cases import draft_order, prompts


def p95(xs):
    return sorted(xs)[ceil(0.95 * len(xs)) - 1]


def stats(group):
    steps = [s for r in group for s in r["steps"]]
    rpc = [s["rpc_ms"] for s in steps]
    frames = [f for r in group for f in r["frames"]]
    ms = [f[3] / 1e6 for f in frames]
    assert len(ms) == len(steps)
    refill = [f[3] / 1e6 for f in frames if f[7]]
    calls = sum(len(r["ids"]) - 1 for r in group)
    seconds = sum(r["seconds"] for r in group)
    pairs = [s for s in steps if len(s["paths"]) == 2]
    return dict(
        tokens=calls,
        rounds=len(steps),
        tokens_per_round=calls / len(steps),
        pairs=len(pairs),
        alt_wins=sum(s["winner"] for s in pairs),
        mean_ms=st.mean(ms),
        median_ms=st.median(ms),
        p95_ms=p95(ms),
        refill=len(refill),
        refill_ms=st.mean(refill),
        rpc_p95=p95(rpc),
        rpc_mean=st.mean(rpc),
        seconds=seconds,
        tps=calls / seconds,
        end_to_end_tps=sum(len(r["ids"]) for r in group)
        / sum(r["seconds"] + r["prefill_seconds"] for r in group),
    )


def audit_frames(rows, frames):
    cursor = 0
    for r in rows:
        events = check(r)
        if not events:
            continue
        portion = frames[cursor : cursor + len(events)]
        assert [(cursor + i, *e) for i, e in enumerate(events, 1)] == [
            (f[0], f[1], f[2], f[4]) for f in portion
        ]
        assert all(f[6] == int(r["variant"] in ("ahead", "balanced")) for f in portion)
        end = None
        for f in portion:
            start = f[1] + f[2]
            refill = end is None or start + 7 > end
            assert f[7] == int(refill) and f[3] > 0
            if refill:
                end = start + 8 if end is None else end + 32
        cursor += len(events)
        r["frames"] = portion[1:]
    assert cursor == len(frames)


def audit(folder):
    root = Path(folder)
    expected = [
        (name, 8180 + i, n, arm, rep, variant)
        for i, (name, _, n) in enumerate(prompts())
        for _, arm, rep, _, variant in draft_order(i)
    ]
    ranks = []
    for rank in range(3):
        assert (root / f"r{rank}-native.exit").read_text().strip() == "0"
        rows = json.loads((root / f"r{rank}-branch.json").read_text())
        assert [
            (r["topic"], r["seed"], len(r["ids"]), r["arm"], r["rep"], r["variant"])
            for r in rows
        ] == expected
        for r in rows:
            assert r["temperature"] == 1.0 and r["capacity"] == 128 and r["matched"]
            selection_checks(r)
        if not rank:
            first = rows
        else:
            assert list(map(identity, rows)) == list(map(identity, first))
        ranks.append(
            dict(
                rss_kib=max(r["rss"]["VmRSS"] for r in rows),
                swap_kib=max(r["rss"]["VmSwap"] for r in rows),
                min_free=min(r["free"] for r in rows),
            )
        )
    frames = json.loads((root / "peer.json").read_text())
    audit_frames(first, frames)
    matches = 0
    paired = 0
    for r in first:
        control = next(
            a for a in first if a["topic"] == r["topic"] and a["arm"] == "target"
        )
        assert r["prompt"] == control["prompt"] and r["ids"] == control["ids"]
        if r["variant"] == "ahead":
            same = next(
                a
                for a in first
                if a["topic"] == r["topic"]
                and a["rep"] == r["rep"]
                and a["variant"] == "standard"
            )
            assert identity(r) == identity(same)
            paired += r["topic"] != "warm"
        if r["arm"] != "target" and r["topic"] != "warm":
            matches += 1
    assert matches == 18 and paired == 6
    out = dict(
        matches=matches, paired=paired, exchanges=len(frames), ranks=ranks, results={}
    )
    for name in ("all", "prose", "code", "report"):
        for variant in ("standard", "ahead", "balanced"):
            group = [
                r
                for r in first
                if r["variant"] == variant
                and r["topic"] != "warm"
                and name in ("all", r["topic"])
            ]
            m = stats(group)
            m["passes"] = [
                stats([r for r in group if r["rep"] == i])["tps"] for i in range(2)
            ]
            out["results"][name + "." + variant] = m
            print(
                name,
                variant,
                m["rounds"],
                m["pairs"],
                *[round(m[k], 3) for k in ("p95_ms", "refill_ms", "rpc_mean", "tps")],
            )
    (root / "summary.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    audit(sys.argv[1] if len(sys.argv) > 1 else "hf-draft")
