"""Compare replicated fixed-state forwards before and after stable selection."""

from collections import Counter
import json
from pathlib import Path


def replay(folder):
    root = Path(folder)
    ranks = []
    for rank in range(3):
        assert (root / f"r{rank}-native.exit").read_text().strip() == "0"
        rows = json.loads((root / f"r{rank}-index-probe.json").read_text())
        assert [(r["pos"], r["repeat"]) for r in rows] == [
            (pos, rep)
            for pos in (
                128,
                400,
                480,
                496,
                504,
                512,
                520,
                528,
                552,
                568,
                576,
                592,
                616,
                648,
                656,
                680,
                736,
                784,
            )
            for rep in range(1, 6)
        ]
        report = {}
        for label, subset in [
            ("below", [r for r in rows if r["pos"] < 512]),
            ("above", [r for r in rows if r["pos"] >= 512]),
        ]:
            report[label] = dict(
                comparisons=len(subset),
                changed=sum(bool(r["changes"]) for r in subset),
                first_observed=Counter(
                    next(iter(r["changes"]), "same") for r in subset
                ),
                logits=sum("40.logits" in r["changes"] for r in subset),
                feedback=sum("40.feedback" in r["changes"] for r in subset),
            )
        if "index" in rows[0]:
            counts = list(map(sum, zip(*(r["index"] for r in rows), strict=True)))
            report["index"] = dict(
                zip(
                    ("active", "invalid", "score_changes", "tied_rows"),
                    counts,
                    strict=True,
                )
            )
        ranks.append(report)
    return ranks


def audit():
    base = replay("repeat-test")
    stable = replay("stable-test")
    for a, b in zip(base, stable, strict=True):
        assert a["below"]["changed"] == 0 and a["above"]["logits"] > 0
        assert a["above"]["first_observed"]["20.selected"] > 0
        assert b["below"]["changed"] == b["above"]["changed"] == 0
        checks = b["index"]
        assert checks["active"] == 8 * 8 * 90 and checks["tied_rows"] > 0
        assert checks["invalid"] == checks["score_changes"] == 0
    result = dict(original=base, stable=stable)
    Path("stable-test/summary.json").write_text(json.dumps(result, indent=2))
    print("Original logit changes", [r["above"]["logits"] for r in base])
    print("Stable logit changes", [r["above"]["logits"] for r in stable])
    return result


if __name__ == "__main__":
    audit()
