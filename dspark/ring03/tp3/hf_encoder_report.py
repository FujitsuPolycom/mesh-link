"""Check one fixed-width encoder-only trial against its full prefill controls."""

import json
import statistics
import sys
from pathlib import Path

from hf_report import check, identity, selection_checks


def compare(group, capacity):
    base, *runs = group
    assert base["arm"] == "target" and not base["encoder_enabled"]
    n = len(base["prompt"])
    eligible = sum(end + 256 < n for end in range(capacity, n, capacity))
    assert len(runs) == 4
    assert [r["rep"] for r in runs] == [0, 0, 1, 1]
    assert [r["encoder_enabled"] for r in runs] in (
        [True, False, False, True],
        [False, True, True, False],
    )
    for r in group:
        assert r["matched"] and r["capacity"] == capacity and r["temperature"] == 1.0
        assert (r["topic"], r["prompt"], r["seed"], r["ids"]) == (
            base["topic"],
            base["prompt"],
            base["seed"],
            base["ids"],
        )
        assert r["state_check"] == base["state_check"]
        selection_checks(r)
    if eligible:
        state = base["state_check"]
        assert state["bytes"] > 0 and state["differences"] == {}
    else:
        assert base["state_check"] is None
    for r in runs:
        assert r["arm"] == "trim" and identity(r)[2:] == identity(runs[0])[2:]
        assert r["prompt_checks"]["encoder_calls"] == (
            eligible if r["encoder_enabled"] else 0
        )
    result = dict(
        topic=base["topic"],
        prompt=n,
        output=len(base["ids"]),
        skipped=eligible,
        compared_bytes=base["state_check"]["bytes"] if eligible else 0,
    )
    for enabled, key in ((False, "full"), (True, "encoder")):
        pair = [r for r in runs if r["encoder_enabled"] == enabled]
        first = [r["first_ready"] for r in pair]
        pre = [r["prefill_seconds"] for r in pair]
        assert all(0 < t <= p for t, p in zip(first, pre, strict=True))
        result[key] = dict(first=first, prefill=pre, tps=n / statistics.mean(pre))
    result["gain_pct"] = 100 * (result["encoder"]["tps"] / result["full"]["tps"] - 1)
    return result


def audit(folder):
    root = Path(folder)
    stats = []
    for i in range(3):
        assert (root / f"r{i}-native.exit").read_text().strip() == "0"
        rows = json.loads((root / f"r{i}-branch.json").read_text())
        assert len(rows) == 45
        capacity = rows[0]["capacity"]
        assert capacity in (512, 1024)
        cases = [compare(rows[j : j + 5], capacity) for j in range(0, len(rows), 5)]
        assert [r["prompt"] for r in cases] == [
            97,
            capacity + 1,
            capacity + 128,
            capacity + 256,
            capacity + 257,
            1025 if capacity == 512 else 1536,
            1536 if capacity == 512 else 1792,
            1903,
            17,
        ]
        assert [r["skipped"] for r in cases] == [
            0,
            0,
            0,
            0,
            1,
            1,
            2 if capacity == 512 else 1,
            3 if capacity == 512 else 1,
            0,
        ]
        assert [r["output"] for r in cases] == [12, 12, 12, 12, 24, 24, 24, 48, 12]
        signatures = [
            (r["capacity"], r["seed"], r["arm"], r["encoder_enabled"], identity(r))
            for r in rows
        ]
        if i == 0:
            first = rows
            expected = signatures
            results = cases
        else:
            assert signatures == expected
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
                compared_bytes=sum(c["compared_bytes"] for c in cases),
            )
        )
    events = [e for r in first for e in check(r)]
    peer = json.loads((root / "peer.json").read_text())
    assert [(i, *e) for i, e in enumerate(events, 1)] == [
        (x[0], x[1], x[2], x[4]) for x in peer
    ]
    assert sum(e[-1] == 7 for e in events) == 36
    eligible = [c for c in results if c["skipped"]]
    rates = {
        key: 2
        * sum(c["prompt"] for c in eligible)
        / sum(sum(c[key]["prefill"]) for c in eligible)
        for key in ("full", "encoder")
    }
    out = dict(
        exchanges=len(events),
        ranks=stats,
        capacity=capacity,
        eligible_tps=rates,
        cases=results,
    )
    (root / "summary.json").write_text(json.dumps(out, indent=2))
    for c in results:
        print(
            c["topic"],
            c["prompt"],
            c["skipped"],
            round(c["full"]["tps"]),
            round(c["encoder"]["tps"]),
            round(c["gain_pct"], 2),
        )
    print(rates)
    return out


if __name__ == "__main__":
    audit(sys.argv[1])
