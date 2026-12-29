"""Audit early predictions against the actual target choices and branch history."""

from collections import Counter
from pathlib import Path
from statistics import median
import json
import math
import sys

from hf_report import selection_checks
from lens_wire import LAYERS, FOCUS, SINGLE, VOCAB, offsets


def boundary(paths, draws):
    """Predict the next draft's branch, consumed input count, and pending token."""
    offset = 0
    for j, path in enumerate(paths):
        if path[1] == draws[0] and draws[offset] == draws[0]:
            n = 1
            while n < len(path) and path[n] == draws[offset + n - 1]:
                n += 1
            return j, n, draws[offset + n - 1]
        offset += len(path)
    return 0, 1, draws[0]


def hypotheses(paths, top, logp):
    """Rank valid outcomes with a product of per-row perturbed softmax scores.

    All sibling paths repeat the same anchor. Score it just once and walk
    each offered root until its first disagreement or an all-accepted bonus.
    Only the five alternatives actually returned for a row are available.
    """
    roots = {p[1] for p in paths}
    assert len(roots) == len(paths)
    candidates = []
    for t, score in zip(top[0], logp[0], strict=True):
        if t not in roots:
            candidates.append((score, (0, 1, t)))
    offset = 0
    for j, path in enumerate(paths):
        if path[1] in top[0]:
            score = logp[0][top[0].index(path[1])]
            for depth in range(1, len(path)):
                child = path[depth + 1] if depth + 1 < len(path) else None
                idx = offset + depth
                for t, value in zip(top[idx], logp[idx], strict=True):
                    if t != child:
                        candidates.append((score + value, (j, depth + 1, t)))
                if child not in top[idx]:
                    break
                score += logp[idx][top[idx].index(child)]
        offset += len(path)
    return [key for _, key in sorted(candidates, reverse=True)]


def audit_record(r, base, frames, start, levels):
    assert (
        r["ids"] == base["ids"]
        and r["seed"] == base["seed"]
        and r["prompt"] == base["prompt"]
    )
    assert base["matched"] and base["temperature"] == 1.0 and base["variant"] == "base"
    selection_checks(r)
    generated = r["ids"][:1]
    for i, (s, b) in enumerate(zip(r["steps"], base["steps"], strict=True)):
        f = frames[start + i]
        assert s["seq"] == f["seq"] == start + i + 1
        assert f["seed"] == (r["seed"] if i == 0 else 0)
        assert (
            s["position"]
            == b["position"]
            == f["pos"]
            == len(r["prompt"]) + len(generated) - 1
        )
        assert s["paths"] == b["paths"] and all(
            p[0] == generated[-1] for p in s["paths"]
        )
        lengths = list(map(len, s["paths"]))
        assert f["lengths"] == lengths + [0] * (3 - len(lengths))
        live = len(offsets(lengths))
        assert s["choices"] == b["choices"][:live] and len(s["greedy"]) == live
        for name in ("winner", "emitted", "committed"):
            assert s[name] == b[name]
        generated.extend(s["emitted"])
        observed = s["observed"]
        assert observed["gpu_ms"] > 0 and len(observed["entries"]) == len(levels)
        assert all(v["mixer"] for v in observed["kind"].values())
        assert set(observed["kind"]) == {str(k) for k in levels[:-1]}
        if i + 1 < len(r["steps"]):
            assert boundary(s["paths"], s["choices"]) == (
                s["winner"],
                s["committed"],
                s["emitted"][-1],
            )
        for level, item in zip(levels, observed["entries"], strict=True):
            a = item["answer"]
            assert (
                a == f["readouts"][str(level)]
                and a["layer"] == level
                and a["seq"] == s["seq"]
            )
            assert len(a["top"]) == live == len(a["greedy"]) == len(a["gap"])
            assert all(
                len(set(row)) == len(row) == 5 and all(0 <= v < VOCAB for v in row)
                for row in a["top"]
            )
            assert (
                a["us"] > 0
                and item["exchange_ms"] > 0
                and (not item["early"] or item["sent_early"])
            )
            assert 0 <= item["remaining_gpu_ms"] <= observed["gpu_ms"]
            if levels in (FOCUS, SINGLE):
                assert a["seen"] == i and len(a["centered"]) == live == len(a["logp"])
                assert all(
                    len(row) == 5 and all(math.isfinite(v) and v <= 1e-5 for v in row)
                    for row in a["logp"]
                )
                if i == 0:
                    assert a["centered"] == a["top"]
            if level == 40:
                assert not item["early"] and not item["sent_early"]
                assert [row[0] for row in a["top"]] == s["choices"]
                assert a["greedy"] == s["greedy"] and a["noise_only"] == f["noise_only"]
            if levels == SINGLE and level == 38:
                ranked = hypotheses(s["paths"], a["top"], a["logp"])
                assert [tuple(x) for x in item["picks"]] == ranked[:8]
                assert not item["ranked_early"] or item["early"]
                assert item["tail_wait_ms"] >= 0
    assert generated == r["ids"]


def stats(rows, levels):
    steps = [
        (s, i < len(r["steps"]) - 1) for r in rows for i, s in enumerate(r["steps"])
    ]
    out = dict(
        rounds=len(steps),
        nonterminal=sum(last for s, last in steps),
        live=sum(len(s["choices"]) for s, _ in steps),
        output_tokens=sum(len(r["ids"]) for r in rows),
        draft_root=sum(s["paths"][0][1] == s["choices"][0] for s, _ in steps),
        noise_root=sum(
            s["observed"]["entries"][-1]["answer"]["noise_only"][0] == s["choices"][0]
            for s, _ in steps
        ),
        median_gpu_ms=median(s["observed"]["gpu_ms"] for s, _ in steps),
        layers={},
    )
    for j, level in enumerate(levels):
        counts = Counter()
        timings = []
        for s, has_next in steps:
            t = s["observed"]["entries"][j]
            a = t["answer"]
            guess = [row[0] for row in a["top"]]
            gold = s["choices"]
            root = gold[0]
            missed = root != s["paths"][0][1]
            counts["first"] += guess[0] == root
            counts["top5"] += root in a["top"][0]
            counts["greedy"] += a["greedy"][0] == s["greedy"][0]
            counts["first_after_miss"] += missed and guess[0] == root
            counts["first_lost"] += not missed and guess[0] != root
            counts["all_live"] += sum(x == y for x, y in zip(guess, gold, strict=True))
            counts["all_greedy"] += sum(
                x == y for x, y in zip(a["greedy"], s["greedy"], strict=True)
            )
            if levels in (FOCUS, SINGLE):
                corrected = [row[0] for row in a["centered"]]
                counts["centered_first"] += corrected[0] == root
            if not has_next:
                continue
            outcome = (s["winner"], s["committed"], s["emitted"][-1])
            pred = boundary(s["paths"], guess)
            counts["early"] += t["early"]
            counts["boundary"] += pred[:2] == outcome[:2]
            counts["exact"] += pred == outcome
            counts["exact_early"] += pred == outcome and t["early"]
            if levels in (FOCUS, SINGLE):
                counts["centered_exact"] += boundary(s["paths"], corrected) == outcome
                ranked = hypotheses(s["paths"], a["top"], a["logp"])
                for k in (1, 2, 4, 8):
                    counts[f"best{k}"] += outcome in ranked[:k]
                    counts[f"best{k}_early"] += outcome in ranked[:k] and t["early"]
                    if "picks" in t:
                        counts[f"ranked{k}_early"] += (
                            outcome in ranked[:k] and t["ranked_early"]
                        )
                if "picks" in t:
                    counts["ranked_early"] += t["ranked_early"]
                    counts["ranked4_over_2ms"] += (
                        outcome in ranked[:4] and t["tail_wait_ms"] >= 2
                    )
            timings.append(t)
        out["layers"][level] = dict(
            counts,
            median_remaining_ms=median(t["remaining_gpu_ms"] for t in timings),
            median_rpc_ms=median(t["exchange_ms"] for t in timings),
            median_head_ms=median(t["answer"]["us"] / 1000 for t in timings),
        )
        if levels == SINGLE and level == 38:
            out["layers"][level]["median_tail_wait_ms"] = median(
                t["tail_wait_ms"] for t in timings
            )
    return out


def audit(root):
    baseline = [
        r
        for r in json.loads((root.parent / "hf-early/r0-branch.json").read_text())
        if r["variant"] == "base" and r["rep"] == 0
    ]
    frames = json.loads((root / "peer.json").read_text())
    levels = tuple(map(int, frames[0]["readouts"]))
    assert levels in (LAYERS, FOCUS, SINGLE)
    ranks = []
    first = []
    for rank in range(3):
        assert (root / f"r{rank}-native.exit").read_text().strip() == "0"
        rows = json.loads((root / f"r{rank}-branch.json").read_text())
        assert [r["topic"] for r in rows] == [
            "warm",
            "prose",
            "code",
            "report",
            "repair",
        ]
        current = 0
        for case, (r, base) in enumerate(zip(rows, baseline, strict=True)):
            assert r["topic"] == base["topic"]
            if not rank:
                audit_record(r, base, frames, current, levels)
            else:
                selection_checks(r)
                ref = first[case]
                assert (
                    r["ids"] == ref["ids"]
                    and r["seed"] == ref["seed"]
                    and r["prompt"] == ref["prompt"]
                )
                assert r["steps"] == [dict(s, observed=None) for s in ref["steps"]]
            current += len(r["steps"])
        assert current == len(frames) == 394
        if rank == 0:
            first = rows
        ranks.append(
            dict(
                max_rss_kib=max(r["rss"]["VmRSS"] for r in rows),
                swap_kib=max(r["rss"]["VmSwap"] for r in rows),
                minimum_free=min(r["free"] for r in rows),
            )
        )
    results = {"all": stats(first[1:], levels)}
    results.update({r["topic"]: stats([r], levels) for r in first[1:]})
    return dict(ranks=ranks, frames=len(frames), layers=levels, results=results)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    report = audit(root)
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    r = report["results"]["all"]
    print(report["ranks"], {k: v for k, v in r.items() if k != "layers"})
    for k, v in r["layers"].items():
        print(
            k,
            *(
                v.get(n)
                for n in (
                    "first",
                    "top5",
                    "first_after_miss",
                    "greedy",
                    "early",
                    "exact",
                    "exact_early",
                    "centered_first",
                    "centered_exact",
                    "best4",
                    "best4_early",
                    "best8",
                )
            ),
            round(v["median_remaining_ms"], 2),
            round(v["median_rpc_ms"], 2),
        )
