"""Audit matched prefill capacities, separating recipe and offload effects."""

import json
from pathlib import Path
import statistics as st
import sys

from hf_report import check, identity, selection_checks


def pair_summary(rows, capacity):
    assert len(rows) == 6
    base = rows[0]
    assert all(
        r["prompt"] == base["prompt"]
        and r["seed"] == base["seed"]
        and r["topic"] == base["topic"]
        and r["temperature"] == 1.0
        for r in rows
    )
    result = dict(
        topic=base["topic"], prompt=len(base["prompt"]), output=len(base["ids"])
    )
    assert rows[0]["arm"] == rows[1]["arm"] == "target"
    assert all(len(r["ids"]) == len(base["ids"]) and r["matched"] for r in rows)
    assert [r["capacity"] for r in rows[:2]] == [128, capacity]
    assert [r["capacity"] for r in rows[2:4]] == [r["capacity"] for r in rows[4:]][::-1]
    for control in rows[:2]:
        size = control["capacity"]
        remote = [r for r in rows[2:] if r["capacity"] == size]
        assert len(remote) == 2 and [r["rep"] for r in remote] == [0, 1]
        assert all(r["arm"] == "trim" and r["ids"] == control["ids"] for r in remote)
        assert identity(remote[0])[2:] == identity(remote[1])[2:]
        times = [r["prefill_seconds"] for r in remote]
        result[size] = dict(
            prefill_steps=control["prompt_checks"]["calls"],
            remote_prefill_s=times,
            first_s=[r["first_ready"] for r in remote],
            prefill_tps=len(base["prompt"]) / st.mean(times),
            control_first_s=control["first_ready"],
            accepted=len(control["ids"]) - 1 - len(remote[0]["steps"]),
            transfer_rows=remote[0]["prefill"][0]["rows"],
        )
    result["first_difference"] = next(
        (
            j
            for j, (a, b) in enumerate(zip(base["ids"], rows[1]["ids"], strict=True))
            if a != b
        ),
        None,
    )
    return result


def audit(folder):
    root = Path(folder)
    stats = []
    for rank in range(3):
        assert (root / f"r{rank}-native.exit").read_text().strip() == "0"
        rows = json.loads((root / f"r{rank}-branch.json").read_text())
        assert len(rows) == 36
        for r in rows:
            selection_checks(r)
            assert 0 < r["first_ready"] <= r["prefill_seconds"]
        sig = [(r["capacity"], r["seed"], r["arm"], identity(r)) for r in rows]
        if not rank:
            expected = sig
            first = rows
        else:
            assert sig == expected
        stats.append(
            dict(
                rss_kib=max(r["rss"]["VmRSS"] for r in rows),
                swap_kib=max(r["rss"]["VmSwap"] for r in rows),
                min_free=min(r["free"] for r in rows),
                checked=sum(
                    r[k]["active"]
                    for r in rows
                    for k in ("prompt_checks", "selection_checks")
                ),
            )
        )
    events = [e for r in first for e in check(r)]
    worker = json.loads((root / "peer.json").read_text())
    assert [(i, *e) for i, e in enumerate(events, 1)] == [
        (x[0], x[1], x[2], x[4]) for x in worker
    ]
    assert sum(e[-1] == 7 for e in events) == 24
    capacity = max(r["capacity"] for r in first)
    assert capacity in (256, 512, 1024)
    cases = [pair_summary(first[i : i + 6], capacity) for i in range(0, 36, 6)]
    assert [(c["topic"], c["prompt"], c["output"]) for c in cases] == [
        ("warm", 99, 16),
        ("tail", capacity + 1, 32),
        ("dispatch", 417, 48),
        ("maintenance", 740, 64),
        ("limit", 1903, 48),
        ("reset", 17, 16),
    ]
    for c in cases:
        print(
            c["topic"],
            c["prompt"],
            c["first_difference"],
            [
                (
                    size,
                    round(c[size]["prefill_tps"], 1),
                    [round(x, 3) for x in c[size]["first_s"]],
                )
                for size in (128, capacity)
            ],
        )
    out = dict(
        capacity=capacity,
        exchanges=len(events),
        ranks=stats,
        cases=cases,
        matched_offloads=sum(r["arm"] == "trim" for r in first),
        matched_tokens=sum(len(r["ids"]) for r in first if r["arm"] == "trim"),
        differing_prompts=sum(c["first_difference"] is not None for c in cases),
    )
    (root / "summary.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    audit(sys.argv[1])
