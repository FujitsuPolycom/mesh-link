"""Compare wider speculative sequences with independent one-token target replays."""

from pathlib import Path
import json
import sys

from hf_report import identity as trial_identity, selection_checks


def identity(record):
    return record["rows"], record["seed"], trial_identity(dict(record, rep=0))


def first_difference(a, b):
    assert len(a) == len(b) and a
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def geometry(r):
    if r["variant"] == "target":
        return 8
    widths = {s["rows"] for s in r["steps"]}
    return next(iter(widths)) if len(widths) == 1 else "adaptive"


def check_probe(samples):
    expected = [
        (a, b, k)
        for a in (8, 12, 16)
        for b in (8, 12, 16)
        for k in ("one", "line", "fork", "repeat")
    ]
    assert [(r["initial"], r["rows"], r["kind"]) for r in samples] == expected
    assert all(not r["changed_from_one"] for r in samples if r["kind"] == "repeat")
    return [r["vote"] for r in samples]


def audit(root):
    trials = json.loads((root.parent / "hf-horizon" / "r0-branch.json").read_text())
    result = {"ranks": [], "cases": []}
    for rank in range(3):
        assert (root / f"r{rank}-native.exit").read_text().strip() == "0"
        data = json.loads((root / f"r{rank}-branch.json").read_text())
        votes = check_probe(data["fixed"])
        controls = data["controls"]
        for r in controls:
            selection_checks(r)
            assert len(r["ids"]) == len(r["steps"]) + 1
            assert r["ids"] == r["prefill"][0]["emitted"] + [
                s["choices"][0] for s in r["steps"]
            ]
            assert all(
                s["committed"] == 1 and s["paths"] == [[r["ids"][i]]]
                for i, s in enumerate(r["steps"])
            )
            if r["rows"] == "adaptive":
                ref = next(
                    x
                    for x in trials
                    if x["topic"] == r["topic"] and x["variant"] == "adaptive"
                )
                expected = [
                    s["rows"] for s in ref["steps"] for _ in range(s["committed"])
                ]
            else:
                expected = [r["rows"]] * len(r["steps"])
            assert [len(s["choices"]) for s in r["steps"]] == expected
        if not rank:
            first = controls
            sample = data["fixed"]
            expected_votes = votes
        else:
            assert votes == expected_votes and list(map(identity, first)) == list(
                map(identity, controls)
            )
        result["ranks"].append(
            dict(
                rss_kib=max(r["rss"]["VmRSS"] for r in controls),
                swap_kib=max(r["rss"]["VmSwap"] for r in controls),
                min_free=min(r["free"] for r in controls),
                changed_within_shape=sum(
                    r["changed_from_one"] > 0 for r in data["fixed"]
                ),
            )
        )
    refs = {(r["topic"], r["rows"]): r for r in first}
    assert len(first) == len(refs)
    for trial in trials:
        rows = geometry(trial)
        ref = refs[trial["topic"], rows]
        assert trial["prompt"] == ref["prompt"] and trial["seed"] == ref["seed"]
        diff = first_difference(trial["ids"], ref["ids"])
        if trial["variant"] == "target":
            assert diff is None
        result["cases"].append(
            dict(
                topic=trial["topic"],
                variant=trial["variant"],
                rep=trial["rep"],
                rows=rows,
                first_difference=diff,
                matched_at_eight=trial["matched"],
            )
        )
    result["fixed"] = sample
    assert (
        len({tuple(row["scores"][t][1] for t in ("1999", "29")) for row in sample}) == 1
    )
    return result


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    summary = audit(folder)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["ranks"])
    for r in summary["fixed"]:
        if r["kind"] == "one":
            print(
                r["initial"], r["rows"], r["vote"], r["scores"], r["changed_from_eight"]
            )
    mismatches = [c for c in summary["cases"] if c["first_difference"] is not None]
    print("Same-width mismatches", len(mismatches), "/", len(summary["cases"]))
    for c in mismatches:
        if c["rep"] == 0:
            print(c)
    if mismatches:
        raise SystemExit(
            "These speculative outputs also changed at matched target width."
        )
