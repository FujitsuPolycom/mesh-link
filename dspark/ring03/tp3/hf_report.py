"""Audit the retained prompt suffix, remote proposals and target-only controls."""

from pathlib import Path
import json
import sys
from math import prod
from branch_report import identity
from tail_report import expected_offer


def expected_draft(r, step):
    default = expected_offer(r, step)
    if r.get("variant") != "balanced":
        return default
    ids = step["candidates"]
    p = step["chances"]
    reach = [prod(p[:i]) for i in range(1, 8)]
    line = 1 + sum(reach)
    fork = 1 + sum(reach[:2]) + p[7] + p[7] * p[9] + p[8]
    pair = 1 + sum(reach[:4]) + p[7] + p[7] * p[9]
    if pair > 1.06 * max(line, fork):
        return [ids[:4], ids[7:9]]
    return default


def check(r):
    length = len(r["prompt"])
    remote = r["arm"] == "trim"
    (prefix,) = r["prefill"]
    assert prefix["position"] == length
    output = prefix["emitted"].copy()
    assert len(output) == 1
    pos = length
    transactions = []
    if remote:
        start = max(0, length - 128)
        assert (prefix["offset"], prefix["rows"]) == (start, length - start)
        transactions.append((start, length - start, 7))
    prior = prefix
    for step in r["steps"]:
        assert step["position"] == pos
        offer = prior["proposed"]
        if remote:
            assert offer == expected_draft(r, prior)
        else:
            assert offer == []
        branches = [offer[:2], offer[7:9], offer[9:10]] if len(offer) == 11 else [offer]
        if offer and isinstance(offer[0], list):
            assert r["variant"] == "balanced" and list(map(len, offer)) == [4, 2]
            branches = offer
        assert step["paths"] == [[output[-1], *b] for b in branches]
        choices = step["choices"]
        assert len(choices) == 8 and all(0 <= t < 129280 for t in choices)
        best = (1, 0, [choices[0]])
        off = 0
        for j, b in enumerate(branches):
            if choices[off] == choices[0]:
                size = 1
                for tok in b:
                    if choices[off + size - 1] != tok:
                        break
                    size += 1
                best = max(best, (size, -j, choices[off : off + size]))
            off += len(b) + 1
        n, idx, emit = best
        assert (
            step["winner"] == -idx
            and step["emitted"] == emit
            and step["committed"] == n
        )
        if remote:
            transactions.append((pos, n, 5))
        pos += n
        output.extend(emit)
        prior = step
    assert output[: len(r["ids"])] == r["ids"] and len(output) - len(r["ids"]) < n
    return transactions


def selection_checks(r):
    """Count every expected source row, including each repeated anchor."""
    n = len(r["prompt"])
    live = sum(len(p) for s in r["steps"] for p in s["paths"])
    # Three half-rate index sources cover the encoder, beginning at the
    # first completed pair. Five full-rate sources run on the decoder suffix.
    capacity = r.get("capacity", 128)
    prompt_blocks = (n + capacity - 1) // capacity
    skipped = (
        sum(n - start - capacity > 256 for start in range(0, n, capacity))
        if r.get("encoder_enabled") and capacity > 256
        else 0
    )
    assert r["prompt_checks"].get("encoder_calls", 0) == skipped
    decoder_rows = sum(min(128, n - i) for i in range(skipped * capacity, n, capacity))
    for name, calls, active in (
        ("prompt_checks", prompt_blocks, 3 * (n - 1) + 5 * decoder_rows),
        ("selection_checks", len(r["steps"]), 8 * live),
    ):
        c = r[name]
        assert c["active"] == active and c["calls"] == calls, (name, c, active, calls)
        assert c["invalid"] == 0 and c["score_changes"] == 0
        assert 0 <= c["tied_rows"] <= active


def audit(folder, *, wide=False):
    root = Path(folder)
    ranks = []
    for rank in range(3):
        assert (root / f"r{rank}-native.exit").read_text().strip() == "0"
        rows = json.loads((root / f"r{rank}-branch.json").read_text())
        if wide:
            for r in rows:
                selection_checks(r)
            ranks.append(
                dict(
                    active=sum(
                        r[name]["active"]
                        for r in rows
                        for name in ("prompt_checks", "selection_checks")
                    ),
                    tied=sum(
                        r[name]["tied_rows"]
                        for r in rows
                        for name in ("prompt_checks", "selection_checks")
                    ),
                    rss_kib=max(r["rss"]["VmRSS"] for r in rows),
                    swap_kib=max(r["rss"]["VmSwap"] for r in rows),
                    min_free_bytes=min(r["free"] for r in rows),
                )
            )
        if rank == 0:
            first = rows
        else:
            assert list(map(identity, rows)) == list(map(identity, first))
    calls = [t for r in first for t in check(r)]
    worker = json.loads((root / "peer.json").read_text())
    assert [(i, *t) for i, t in enumerate(calls, 1)] == [
        (x[0], x[1], x[2], x[4]) for x in worker
    ]
    assert len(first) == 10
    if wide:
        return wide_report(root, first, calls, ranks)
    independent = json.loads(
        (root.parent / "hf-controls" / "r0-branch.json").read_text()
    )
    assert len(independent) == 5
    for i in (1, 2):
        copy = json.loads(
            (root.parent / "hf-controls" / f"r{i}-branch.json").read_text()
        )
        assert list(map(identity, copy)) == list(map(identity, independent))
    for i in range(3):
        assert (
            root.parent / "hf-controls" / f"r{i}-native.exit"
        ).read_text().strip() == "0"
    results = []
    for a, b, control in zip(first[::2], first[1::2], independent, strict=True):
        assert (
            a["arm"] == "target" and b["arm"] == "trim" and a["prompt"] == b["prompt"]
        )
        assert a["seed"] == b["seed"] and a["temperature"] == b["temperature"] == 1.0
        assert a["ids"] == b["ids"] and len(a["ids"]) > 1, ("offload", a["topic"])
        assert (
            a["ids"] == control["ids"]
            and a["prompt"] == control["prompt"]
            and a["seed"] == control["seed"]
        ), ("repeat", a["topic"])
        results.append(
            dict(
                topic=b["topic"],
                prompt=len(b["prompt"]),
                output=len(b["ids"]),
                feedback_rows=b["prefill"][0]["rows"],
                rounds=len(b["steps"]),
                accepted_in_budget=len(b["ids"]) - 1 - len(b["steps"]),
                target_first_s=a["first_ready"],
                remote_first_s=b["first_ready"],
                prefill_s=b["prefill_seconds"],
                decode_tps=b["tps"],
            )
        )
    assert [r["prompt"] for r in results] == [99, 128, 129, 417, 17]
    assert sum(r["accepted_in_budget"] for r in results) > 0
    report = dict(cases=results, exchanges=len(calls))
    (root / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def wide_report(root, rows, calls, ranks):
    from long_report import windows

    cases = []
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["arm"] == "target" and b["arm"] == "trim"
        assert a["prompt"] == b["prompt"] and a["seed"] == b["seed"]
        assert a["temperature"] == b["temperature"] == 1.0 and a["ids"] == b["ids"]
        n, m = len(b["prompt"]), len(b["ids"])
        cases.append(
            dict(
                topic=b["topic"],
                seed=b["seed"],
                prompt=n,
                output=m,
                prompt_blocks=b["prompt_checks"]["calls"],
                feedback_rows=b["prefill"][0]["rows"],
                feedback_start=b["prefill"][0]["offset"],
                rounds=len(b["steps"]),
                accepted_in_budget=m - 1 - len(b["steps"]),
                first_s=b["first_ready"],
                prefill_tps=n / b["prefill_seconds"],
                decode_tps=b["tps"],
                quarters=windows([b]),
                first_eos=b["ids"].index(1) if 1 in b["ids"] else None,
            )
        )
    assert [(x["prompt"], x["output"]) for x in cases] == [
        (513, 32),
        (417, 384),
        (740, 1024),
        (1903, 128),
        (17, 32),
    ]
    assert len([c for c in calls if c[2] == 7]) == 5 and all(
        r["tied"] > 0 for r in ranks
    )
    out = dict(exchanges=len(calls), ranks=ranks, cases=cases)
    (root / "summary.json").write_text(json.dumps(out, indent=2))
    for c in cases:
        print(
            c["topic"],
            c["prompt"],
            c["output"],
            c["feedback_rows"],
            c["rounds"],
            round(c["decode_tps"], 2),
        )
    return out


if __name__ == "__main__":
    audit(sys.argv[1], wide="--wide" in sys.argv[2:])
