"""Offline checks for the long-context, late-fork DSpark experiment."""

from collections import defaultdict
import json
from math import prod
from pathlib import Path
import statistics as st
import sys

from branch_report import identity
from long_cases import schedule
from tail_report import audit_record, expected_offer, rate


def offer(r, s):
    candidates, p = s["candidates"], s["chances"]
    base = expected_offer(r, s)
    if r["arm"] not in ("later", "scored"):
        return base
    for k in (1, 2):
        assert candidates[k] != candidates[k + 9]
        assert 0 <= p[k + 9] <= p[k] and p[k] + p[k + 9] <= 1.00001
    if r["arm"] == "scored" or p[0] < 0.65 or len(base) in (5, 6, 7):
        return base
    second, third = p[0] * p[10], p[0] * p[1] * p[11]
    if max(second, third) < 0.08 or max(second, third) < p[7]:
        return base
    if second >= third:
        if p[1] <= 0.75:
            return [candidates[:4], [candidates[0], candidates[10]]]
    elif p[2] <= 0.75 and (len(base) != 4 or third > prod(p[:4])):
        return [candidates[:3], [*candidates[:2], candidates[11]]]
    return base


def windows(rows):
    # Assign a complete round to the quarter containing its first new token.
    result = [[] for i in range(4)]
    for r in rows:
        count = 0
        budget = len(r["ids"]) - 1
        for s in r["steps"]:
            n = min(s["committed"], budget - count)
            assert n > 0
            result[4 * count // budget].append((n, s["seconds"]))
            count += n
        assert count == budget
    return [
        dict(
            tokens=sum(n for n, _ in q),
            rounds=len(q),
            tps=sum(n for n, _ in q) / sum(t for _, t in q),
            yield_per_round=st.mean(n for n, _ in q),
        )
        for q in result
    ]


def through_stop(r):
    """Include the first EOS and charge its entire round, ignoring later work."""
    ids = r["ids"]
    end = ids.index(1) + 1 if 1 in ids else len(ids)
    used = 1
    seconds = 0.0
    for step in r["steps"]:
        if used >= end:
            break
        used += step["committed"]
        seconds += step["seconds"]
    assert used >= end
    return end - 1, seconds


def matched_forks(groups):
    """Compare only rounds starting at the same observed target prefix.

    Different round boundaries can eliminate later matches. These local
    diagnostics explain costs, while the full request decides throughput.
    """
    result = {}
    for depth in (2, 3):
        matches = []
        for (topic, rep, seed), g in groups.items():
            if rep < 0 or "scored" not in g or not seed:
                continue
            control = g["scored"]
            candidate = g["later"]
            baseline = {s["position"]: s for s in control["steps"][:-1]}
            for s in candidate["steps"][:-1]:
                if len(s["paths"]) != 2 or len(s["paths"][1]) != depth + 1:
                    continue
                pos = s["position"]
                done = pos - len(candidate["prompt"]) + 1
                if (
                    pos not in baseline
                    or candidate["ids"][:done] != control["ids"][:done]
                ):
                    continue
                matches.append((baseline[pos], s))
        if matches:
            result[depth] = dict(
                rounds=len(matches),
                baseline_tokens=sum(a["committed"] for a, b in matches),
                later_tokens=sum(b["committed"] for a, b in matches),
                baseline_ms=1000 * st.mean(a["seconds"] for a, b in matches),
                later_ms=1000 * st.mean(b["seconds"] for a, b in matches),
                improved=sum(b["committed"] > a["committed"] for a, b in matches),
                regressed=sum(b["committed"] < a["committed"] for a, b in matches),
            )
    return result


def summary(rows):
    steps = [s for r in rows for s in r["steps"]]
    pairs = [s for s in steps if len(s["paths"]) == 2]

    def by_depth(d):
        group = [s for s in pairs if len(s["paths"][1]) == d + 1]
        return dict(
            attempts=len(group),
            wins=sum(s["winner"] for s in group),
            reached=sum(s["choices"][: d - 1] == s["paths"][0][1:d] for s in group),
        )

    eos = [r["ids"].index(1) if 1 in r["ids"] else None for r in rows]
    counted, seconds = zip(*(through_stop(r) for r in rows))
    rpc = {}
    if rows[0]["arm"] != "target":
        response = 100 if rows[0]["arm"] in ("scored", "later") else 88
        elapsed = sum(r["seconds"] for r in rows)
        payload = sum(16 + 3072 * s["committed"] + response for s in steps)
        rpc = dict(
            app_bytes=payload,
            app_mbps=payload * 8e-6 / elapsed,
            rpc_share=sum(s["rpc_ms"] for s in steps) / 1000 / elapsed,
            median_rpc_ms=st.median(s["rpc_ms"] for s in steps),
        )
    return dict(
        requests=len(rows),
        transport=rpc,
        decode_tps=rate(rows),
        decode_through_stop_tps=sum(counted) / sum(seconds) if sum(seconds) else None,
        decode_through_stop_tokens=sum(counted),
        per_pass=[
            rate(sub) for i in (0, 1) if (sub := [r for r in rows if r["rep"] == i])
        ],
        rounds=len(steps),
        tokens_per_round=sum(len(r["ids"]) - 1 for r in rows) / len(steps),
        mean_round_ms=1e3 * st.mean(s["seconds"] for s in steps),
        live_rows=sum(sum(map(len, s["paths"])) for s in steps),
        depth2=by_depth(2),
        depth3=by_depth(3),
        root_forks=sum(len(s["paths"]) == 3 for s in steps),
        quarters=windows(rows),
        first_eos_indices=eos,
        prefill_tps=sum(len(r["prompt"]) for r in rows)
        / sum(r["prefill_seconds"] for r in rows),
        median_first_token_s=st.median(r["first_ready"] for r in rows),
        end_to_end_tps=sum(len(r["ids"]) for r in rows)
        / sum(r["elapsed"] for r in rows),
    )


def audit(folder):
    root = Path(folder)
    ranks = []
    score_audit = []
    for i in range(3):
        assert (root / f"r{i}-native.exit").read_text().strip() == "0"
        log = (root / f"r{i}-native.log").read_text()
        assert "decision gather passed" in log and "finished" in log
        rows = json.loads((root / f"r{i}-branch.json").read_text())
        signatures = [
            (r["arm"], r["seed"], r["temperature"], identity(r)) for r in rows
        ]
        if not i:
            expected = signatures
            first = rows
            canonical = "selection_checks" in rows[0]
        else:
            assert signatures == expected
        if canonical:
            for r in rows:
                assert r["selection_checks"]["calls"] == len(r["prefill"]) + len(
                    r["steps"]
                )
            score_audit.append(
                {
                    key: sum(r["selection_checks"][key] for r in rows)
                    for key in ("active", "invalid", "score_changes", "tied_rows")
                }
            )
        ranks.append(
            dict(
                peak_sampled_rss_kib=max(r["rss"]["VmRSS"] for r in rows),
                max_swap_kib=max(r["rss"]["VmSwap"] for r in rows),
                min_free_bytes=min(r["free"] for r in rows),
            )
        )
    assert [
        (r["topic"], len(r["ids"]), r["rep"], r["seed"], r["arm"]) for r in first
    ] == [
        (t, n, rep, seed, arm)
        for t, _, n, rep, seed, arms in schedule(canonical=canonical)
        for arm in arms
    ]
    events = [e for r in first for e in audit_record(r, offer_rule=offer)]
    peer = json.loads((root / "peer.json").read_text())
    assert [(i, *e) for i, e in enumerate(events, 1)] == [
        (s[0], s[1], s[2], s[4]) for s in peer
    ]
    groups = defaultdict(dict)
    suites = defaultdict(list)
    for r in first:
        assert r["temperature"] == float(bool(r["seed"]))
        assert (
            0 < r["first_ready"] <= r["prefill_seconds"]
            and r["elapsed"] >= r["seconds"] + r["prefill_seconds"]
        )
        groups[r["topic"], r["rep"], r["seed"]][r["arm"]] = r
        if r["rep"] < 0:
            continue
        label = (
            "stress" if len(r["ids"]) == 1024 else "sampled" if r["seed"] else "greedy"
        )
        suites[label + "." + r["arm"]].append(r)
    checks = controls = 0
    differences = []
    paired = []
    trace_pairs = 0
    trace_differences = []
    exact = defaultdict(list)
    for (topic, rep, seed), g in groups.items():
        ref = g.get("target", g["trim"])
        for name, r in g.items():
            assert ref["prompt"] == r["prompt"]
            if r is ref:
                continue
            if rep >= 0:
                checks += 1
                controls += int("target" in g)
            if r["ids"] != ref["ids"]:
                first_diff = next(
                    i for i, (x, y) in enumerate(zip(r["ids"], ref["ids"])) if x != y
                )
                differences.append([topic, seed, name, ref["arm"], first_diff])
        if rep >= 0:
            if "scored" in g:
                trace_pairs += 1
                # A change in scored proposals is a failed reproducibility
                # check even if the resulting output token IDs still match.
                for a, b in zip(
                    g["trim"]["prefill"] + g["trim"]["steps"],
                    g["scored"]["prefill"] + g["scored"]["steps"],
                    strict=True,
                ):
                    fields = [
                        k
                        for k in (
                            "paths",
                            "choices",
                            "committed",
                            "candidates",
                            "chances",
                        )
                        if (
                            a.get(k, [])[:10] != b.get(k, [])[:10]
                            if k in ("candidates", "chances")
                            else a[k] != b[k]
                        )
                    ]
                    if fields:
                        trace_differences.append([topic, seed, a["position"], fields])
                        break
                else:
                    if all(r["ids"] == ref["ids"] for r in g.values()):
                        for arm in ("trim", "scored", "later"):
                            exact[arm].append(g[arm])
            paired.append(
                dict(
                    topic=topic,
                    seed=seed,
                    n_prompt=len(ref["prompt"]),
                    n_output=len(ref["ids"]),
                    tps={a: r["tps"] for a, r in g.items()},
                    ttft={a: r["first_ready"] for a, r in g.items()},
                )
            )
    out = dict(
        score_audit=score_audit,
        exchanges=len(peer),
        ranks=ranks,
        checks=checks,
        controls=controls,
        scored_trace_pairs=trace_pairs,
        trace_differences=trace_differences,
        matched_sampled_summary={arm: summary(v) for arm, v in exact.items()},
        matched_forks=matched_forks(groups),
        differences=differences,
        pairs=paired,
        summary={k: summary(v) for k, v in suites.items()},
    )
    (root / "summary.json").write_text(json.dumps(out, indent=2))
    for k, v in out["summary"].items():
        print(k, round(v["decode_tps"], 2), v["rounds"], v["depth2"], v["depth3"])
    print(
        len(peer),
        "frames",
        checks,
        "comparisons",
        controls,
        "controls",
        "differences",
        differences,
    )
    if (
        trace_differences
        or differences
        or any(x["invalid"] or x["score_changes"] for x in score_audit)
    ):
        print("FAIL: parity not established", trace_differences)
    return out


if __name__ == "__main__":
    result = audit(sys.argv[1] if len(sys.argv) > 1 else "long-test")
    sys.exit(
        int(
            bool(
                result["differences"]
                or result["trace_differences"]
                or any(
                    x["invalid"] or x["score_changes"] for x in result["score_audit"]
                )
            )
        )
    )
