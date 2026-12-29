"""Reconcile every TP3 acceptance decision with the RTX worker and target control."""

from collections import Counter
import json
from pathlib import Path
from statistics import mean, median
import sys

from draft_cases import prompts
from hf_report import identity, selection_checks
from horizon import ARMS, layout


def verify_one(r, frames, cursor):
    prompt = r["prompt"]
    (first,) = r["prefill"]
    ids = first["emitted"][:]
    pos = len(prompt)
    assert len(ids) == 1 and first["position"] == pos
    prior = first
    prev = None
    for step in r["steps"]:
        assert step["position"] == pos
        paths, choices = step["paths"], step["choices"]
        if r["variant"] == "target":
            assert paths == [[ids[-1]]] and step["emitted"] == choices[:1]
            assert step["committed"] == 1 and step["winner"] == 0
        else:
            f = frames[cursor]
            cursor += 1
            assert (
                f["seq"] == cursor
                and f["anchor"] == ids[-1]
                and f["arm"] == r["variant"]
            )
            assert (f["pos"], f["count"], f["seed"], f["winner"]) == (
                (prior["position"], prior["committed"], 0, prior["winner"])
                if prev
                else (max(0, pos - 128), min(128, pos), r["seed"], 0)
            )
            assert f["hit"] == bool(
                prev
                and (
                    f["arm"] == "overlap" or (f["arm"] == "guarded" and f["count"] == 1)
                )
            )
            assert f["pos"] + f["count"] == pos and f["rows"] == step["rows"] == len(
                choices
            )
            assert f["paths"] == paths == [[ids[-1], *p] for p in prior["proposed"]]
            assert (f["rows"], paths) == layout(f["arm"], ids[-1], f["values"])
            expected = (
                sum(len(p) - 1 for p in paths) + 1
                if f["arm"] == "overlap"
                else int(f["arm"] == "guarded")
            )
            assert f["prepared"] == expected and f["reply_ns"] > 0
            assert all(0 <= t < 129280 for t in choices)
            offset = 0
            best = (1, 0, choices[:1])
            for i, p in enumerate(paths):
                if choices[offset] == choices[0]:
                    take = 1
                    for t in p[1:]:
                        if choices[offset + take - 1] != t:
                            break
                        take += 1
                    best = max(best, (take, -i, choices[offset : offset + take]))
                offset += len(p)
            n, idx, answer = best
            answer = answer[: len(r["ids"]) - len(ids)]
            assert (
                step["winner"] == -idx
                and step["emitted"] == answer
                and step["committed"] == len(answer)
            )
            prev = f
        ids.extend(step["emitted"])
        pos += step["committed"]
        prior = step
    assert ids == r["ids"] and prior["proposed"] == []
    return cursor


def stats(records):
    steps = [s for r in records for s in r["steps"]]
    frames = [f for r in records for f in r["frames"][1:]]
    tokens = sum(len(r["ids"]) - 1 for r in records)
    elapsed = sum(r["seconds"] for r in records)
    hits = [f for f in frames if f["hit"]]
    assert len(steps) == len(frames) + len(records)
    overlaps = [
        (s["seconds"] * 1e3 - s["rpc_ms"] - f["background_ns"] / 1e6, f["prepared"])
        for r in records
        for s, f in zip(r["steps"][:-1], r["frames"][:-1], strict=True)
        if f["prepared"]
    ]
    first_divergence = Counter()
    extra = 0
    early = Counter()
    root_rank = Counter()
    for rec in records:
        for step, frame in zip(rec["steps"], rec["frames"], strict=True):
            logits = frame["values"]
            width = (len(logits) - 6) // 2
            roots = [int(logits[i]) for i in (0, width, width + 2)]
            assert len(set(roots)) == 3 and roots[0] == step["paths"][0][1]
            token = step["choices"][0]
            root_rank[roots.index(token) + 1 if token in roots else "other"] += 1
    for s in steps:
        p = s["paths"][0][1:]
        diff = next((i + 1 for i, t in enumerate(p) if s["choices"][i] != t), None)
        first_divergence[diff or "full"] += 1
        if s["winner"]:
            extra += s["committed"] - 1
        if diff is not None:
            early["depth_1_3" if diff <= 3 else "deeper"] += 1
    body_overlaps = [f["background_ns"] / 1e6 for f in frames if f["prepared"]]
    return dict(
        matches=sum(r["matched"] for r in records),
        runs=len(records),
        tokens=tokens,
        rounds=len(steps),
        output_per_round=tokens / len(steps),
        seconds=elapsed,
        tps=tokens / elapsed,
        without_exchange_estimate=tokens
        / (elapsed - sum(s.get("rpc_ms", 0) for s in steps) / 1000),
        forecast_branches=sum(n for _, n in overlaps),
        forecast_min_margin_ms=min((v for v, _ in overlaps), default=None),
        forecast_median_margin_ms=median(v for v, _ in overlaps) if overlaps else None,
        ms_per_round=elapsed * 1000 / len(steps),
        rpc_ms=mean(s["rpc_ms"] for s in steps if "rpc_ms" in s),
        reply_ms=median(f["reply_ns"] for f in frames) / 1e6,
        hit_reply_ms=median(f["reply_ns"] for f in hits) / 1e6 if hits else None,
        background_ms=median(f["background_ns"] for f in frames) / 1e6,
        background_p95_ms=sorted(body_overlaps)[int(0.95 * len(body_overlaps))]
        if body_overlaps
        else None,
        hits=len(hits),
        frames=len(frames),
        rows=dict(Counter(s["rows"] for s in steps)),
        committed=dict(Counter(s["committed"] for s in steps)),
        first_misses=sum(s["choices"][0] != s["paths"][0][1] for s in steps),
        root_rank=dict(root_rank),
        forks=sum(s["fork"] for s in steps),
        side_wins=sum(s["winner"] != 0 for s in steps),
        side_extra_tokens=extra,
        primary_first_miss=dict(first_divergence),
        primary_misses=dict(early),
        passes=[
            sum(len(r["ids"]) - 1 for r in records if r["rep"] == j)
            / sum(r["seconds"] for r in records if r["rep"] == j)
            for j in range(2)
        ],
    )


def audit(root):
    frames = json.loads((root / "peer.json").read_text())
    ranks = []
    expected = []
    for i, (name, _, length) in enumerate(prompts()):
        arms = list(ARMS)
        if i % 2:
            arms.reverse()
        order = [("target", 0)] + [
            (a, j)
            for j in range(2 if i else 1)
            for a in (arms if not j else arms[::-1])
        ]
        expected.extend((name, length, 8180 + i, arm, j) for arm, j in order)
    for rank in range(3):
        rows = json.loads((root / f"r{rank}-branch.json").read_text())
        assert [
            (r["topic"], len(r["ids"]), r["seed"], r["variant"], r["rep"]) for r in rows
        ] == expected
        cursor = 0
        for r in rows:
            if r["variant"] == "target":
                control = r
            assert r["prompt"] == control["prompt"] and r["temperature"] == 1.0
            assert r["matched"] == (r["ids"] == control["ids"])
            selection_checks(r)
            end = verify_one(r, frames, cursor)
            r["frames"] = frames[cursor:end]
            cursor = end
        assert cursor == len(frames)
        if rank == 0:
            first = rows
        else:
            assert list(map(identity, rows)) == list(map(identity, first))
        code = int((root / f"r{rank}-native.exit").read_text().strip())
        if code:
            assert (
                "at least one variant changed target IDs"
                in (root / f"r{rank}-native.log").read_text()
            )
        ranks.append(
            dict(
                exit=code,
                rss_kib=max(r["rss"]["VmRSS"] for r in rows),
                swap_kib=max(r["rss"]["VmSwap"] for r in rows),
                min_free=min(r["free"] for r in rows),
            )
        )
    summary = dict(
        ranks=ranks,
        exchanges=len(frames),
        results={},
        mismatches=[
            (r["topic"], r["variant"], r["rep"], r["first_difference"])
            for r in first
            if not r["matched"]
        ],
    )
    for topic in ("all", "prose", "code", "report"):
        summary["results"][topic] = {
            arm: stats(
                [
                    r
                    for r in first
                    if r["topic"] != "warm"
                    and (topic == "all" or r["topic"] == topic)
                    and r["variant"] == arm
                ]
            )
            for arm in ARMS
        }
    return summary


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    result = audit(folder)
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["ranks"], result["exchanges"], result["mismatches"])
    for topic, group in result["results"].items():
        for arm, item in group.items():
            print(
                topic,
                arm,
                item["matches"],
                item["rounds"],
                round(item["tps"], 2),
                round(item["rpc_ms"], 2),
                item["rows"],
                item["side_wins"],
            )
    if result["mismatches"]:
        raise SystemExit(
            "Mismatched outputs invalidate the affected performance comparisons."
        )
