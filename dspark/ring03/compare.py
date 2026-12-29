"""Validate the two endpoint timelines before comparing fixed-work decode."""

import csv
import json
from pathlib import Path
import statistics as st
from analyze_pipeline import check

base = Path(__file__).resolve().parent / "pipeline"


def rates(directory):
    path = base / directory
    check(path)
    return json.loads((path / "results.json").read_text())


def timeline(trace, log):
    worker = json.loads((base / trace).read_text())
    rows = list(csv.reader((base / log / "mesh.csv").read_text().splitlines()))
    assert len(worker) >= len(rows) > 0
    for i, (a, b) in enumerate(zip(worker, rows), 1):
        seq, pos, n, ns, action, ahead = a
        sid, mode, first, count, kind, elapsed = b
        assert seq == int(sid) == i
        assert int(kind) == action
        assert n == min(128, int(count)) and pos == int(first) + int(count) - n
        assert 0 < ns and (ahead > 0) == (action in (1, 2))
        assert mode in ("ahead", "adaptive") or action in (0, 3)
        assert int(elapsed) > 0
    return len(rows)


def main():
    five = rates("fixed")
    seven = rates("fixed7")
    mixed = rates("mixed7")
    fixed = [
        json.loads(p.read_text())
        for d in ["fixed", "fixed7"]
        for p in sorted((base / d).glob("fixed*.json"))
    ]
    reference = fixed[0]["ids"]
    same = sum(r["ids"] == reference for r in fixed)

    def delta(a, b):
        return round(100 * (a["decode_tps"] / b["decode_tps"] - 1), 3)

    result = dict(
        traced_five=timeline("steps.json", "fixed"),
        traced_seven=timeline("steps7.json", "mixed7"),
        matches=same,
        total=len(fixed),
        remote_seven_vs_five_pct=delta(seven["remote"], five["remote"]),
        local_seven_vs_five_pct=delta(seven["local"], five["local"]),
        offload_vs_local_seven_pct=delta(seven["remote"], seven["local"]),
        offload_vs_local_mixed_seven_pct=delta(mixed["remote"], mixed["local"]),
    )
    for width, records in [(5, fixed[:16]), (7, fixed[16:])]:
        for mode in ("local", "remote"):
            rs = [r for r in records if r["mode"] == mode]
            assert len(rs) == 4
            result[f"{mode}_{width}_ms_per_round"] = st.mean(
                1000
                * (len(r["ids"]) - r["first_batch"])
                / r["decode_tps"]
                / r["metrics"]["vllm:spec_decode_num_drafts_total"]
                for r in rs
            )
    print(result)
    (base / "comparison.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
