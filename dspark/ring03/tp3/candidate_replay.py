"""Offline best-case path selection on temperature-one, eight-row TP3 traces.

Run from the TP3 directory. The selector knows the reference output and pays
nothing for alternative proposals. The answer is specific to recorded starts
and prefixes and is neither a timing measurement nor a bound on unseen drafts.
"""

from pathlib import Path
import json
import collections
from horizon_report import audit
from early_report import audit as audit_early

h = Path("hf-horizon")
e = Path("hf-early")
assert audit(h)["exchanges"] == 3430 and audit_early(e)["frames"] == 1526
rows = json.loads((h / "r0-branch.json").read_text())
other = json.loads((e / "r0-branch.json").read_text())
frames = json.loads((h / "peer.json").read_text())
off = 0
for r in rows:
    if r["variant"] == "target":
        continue
    end = off + len(r["steps"])
    r["offers"] = [
        (list(map(int, f["values"][: (len(f["values"]) - 6) // 2 + 3])), [])
        for f in frames[off:end]
    ]
    off = end
assert off == len(frames)


def match(guess, actual):
    """Count matching guesses and the target correction or bonus within budget."""
    k = 0
    for a, b in zip(guess, actual):
        if a != b:
            break
        k += 1
    return min(k + 1, len(actual))


def possible(offers, kind):
    ids = offers[0]
    k = 7 if kind == "e" else (len(ids) - 3)
    paths = [ids[:7], ids[k : k + 2], ids[k + 2 : k + 3]]
    if kind == "e":
        if len(ids) == 12:
            paths.extend([ids[:1] + [ids[10]], ids[:2] + [ids[11]]])
        elif len(ids) == 11:
            paths[-1] = ids[9:11]
    return paths


def fewest(y, candidates):
    """Choose any recorded path and truncate it to end at another recorded start.

    Index 1 follows prefill. An unrecorded position supplies no hypothetical draft.
    """
    best = {len(y): 0}
    for pos in sorted(candidates, reverse=True):
        cap = max(match(p, y[pos:]) for p in candidates[pos])
        best[pos] = 1 + min(
            [best[q] for q in range(pos + 1, pos + cap + 1) if q in best] + [10000]
        )
    return best[1]


def solve(topic):
    base = next(
        r
        for r in rows
        if r["topic"] == topic and r["variant"] == "base" and r["rep"] == 0
    )
    target = next(r for r in rows if r["topic"] == topic and r["variant"] == "target")
    y = target["ids"]
    n = len(y)
    assert y == base["ids"]
    buckets = [collections.defaultdict(list) for _ in range(4)]
    count = collections.Counter()
    for kind, source in (("h", rows), ("e", other)):
        for r in source:
            if (
                r["rep"] != 0
                or r["variant"] == "target"
                or r["topic"] != topic
                or not r["matched"]
            ):
                continue
            if any(s["rows"] != 8 for s in r["steps"]):
                continue
            assert (
                y == r["ids"]
                and base["prompt"] == r["prompt"]
                and r["temperature"] == 1
                and r["seed"] == base["seed"]
            )
            for s, offer in zip(r["steps"], r["offers"], strict=True):
                pos = s["position"] - len(r["prompt"]) + 1
                assert (
                    s["paths"][0][0] == y[pos - 1]
                    and s["emitted"] == y[pos : pos + s["committed"]]
                )
                offered = [p[1:] for p in s["paths"]]
                available = possible(offer, kind)
                assert max(match(p, y[pos:]) for p in offered) == s["committed"]
                assert max(match(p, y[pos:]) for p in available) >= s["committed"]
                if kind == "h" and r["variant"] == "base":
                    buckets[0][pos] += offered
                    buckets[1][pos] += available
                if r["variant"] == "base" or kind == "e":
                    buckets[2][pos] += available
                buckets[3][pos] += available
    for s in base["steps"]:
        pos = s["position"] - len(base["prompt"]) + 1
        for k, b in enumerate(buckets):
            delta = max(match(p, y[pos:]) for p in b[pos]) - s["committed"]
            count[k, "potential"] += delta
            count[k, "improve"] += int(delta > 0)
            count[k, "miss"] += int(
                max(match(p, y[pos:]) for p in b[pos]) == 1 and n - pos > 1
            )
    assert fewest(y, buckets[0]) == len(base["steps"])
    return dict(
        topic=topic,
        decode=n - 1,
        actual=len(base["steps"]),
        oracle=[
            dict(
                rounds=fewest(y, b),
                observed_starts=len(b),
                better_starts=count[k, "improve"],
                extra_at_fixed_starts=count[k, "potential"],
                no_root=count[k, "miss"],
            )
            for k, b in enumerate(buckets)
        ],
    )


data = [solve(t) for t in ("prose", "code", "report")]
names = ["offered", "untrimmed", "plus_second_guess", "all_recorded_eight_row"]
totals = {
    name: {key: sum(d["oracle"][i][key] for d in data) for key in data[0]["oracle"][0]}
    for i, name in enumerate(names)
}
assert all(
    x["oracle"][i]["rounds"] >= x["oracle"][i + 1]["rounds"]
    for x in data
    for i in range(3)
)
for item in data:
    item["oracle"] = dict(zip(names, item["oracle"], strict=True))
print(
    json.dumps(
        dict(decode_tokens=sum(d["decode"] for d in data), totals=totals, topics=data),
        indent=2,
    )
)
