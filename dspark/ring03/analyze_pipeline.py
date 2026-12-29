"""Join the per-request records with rank 1's traced, in-order RPCs."""

import csv
from pathlib import Path
import json
import statistics as st
import sys


def check(path):
    path = Path(path)
    fixed = path.name.startswith("fixed")
    width = 7 if path.name.endswith("7") else 5
    files = sorted(path.glob("fixed*.json" if fixed else "mix*.json"))
    assert len(files) == (8 if fixed and width == 7 else 16), files
    # Actual mixed request order alternates forward and reverse.
    if not fixed:
        topics = (
            ["code", "story", "list", "long"]
            if width == 7
            else ["code", "story", "long", "list"]
        )
        files = [
            path / f"mix{i}-{topic}.json"
            for i in range(4)
            for topic in (topics if i % 2 == 0 else topics[::-1])
        ]
    requests = [json.loads(f.read_text()) for f in files]
    groups = []
    previous = None
    for seq, mode, pos, count, kind, ns in csv.reader(
        (path / "mesh.csv").read_text().splitlines()
    ):
        seq, pos, count, kind, ns = map(int, (seq, pos, count, kind, ns))
        if pos == 0:
            groups.append([])
        assert groups and (previous is None or previous + 1 == seq)
        previous = seq
        if pos:
            prior = groups[-1][-1]
            assert pos == prior[1] + prior[2]
            if kind == 2:
                assert prior[3] in (1, 2) and count == 6
        groups[-1].append((mode, pos, count, kind, ns))
    # The final group is the flush request. All earlier requests are complete.
    n = sum(r["mode"] != "local" for r in requests)
    assert len(groups) > n
    remote = iter(groups[-n - 1 : -1])
    buckets = {}
    for r in requests:
        key = r["mode"]
        m = r["metrics"]
        rounds = int(m["vllm:spec_decode_num_drafts_total"])
        assert (
            rounds > 0
            and m["vllm:spec_decode_num_draft_tokens_total"] == width * rounds
        )
        group = [] if key == "local" else next(remote)
        assert key == "local" or (
            all(g[0] == key for g in group) and rounds <= len(group) <= rounds + 3
        )
        assert len(r["ids"]) == (384 if fixed else 256 if width == 7 else 192)
        assert r["first_batch"] == 1 and not (
            r["usage"].get("prompt_tokens_details") or {}
        ).get("cached_tokens", 0)
        b = buckets.setdefault(key, [])
        b.append((r, group))
    summary = {"unique_outputs": len({tuple(r["ids"]) for r in requests})}
    for mode, pairs in buckets.items():
        records = [r for r, g in pairs]
        steps = [s for r, grp in pairs for s in grp[1:]]
        rates = [r["decode_tps"] for r in records]
        metrics = [r["metrics"] for r in records]
        rounds = sum(m["vllm:spec_decode_num_drafts_total"] for m in metrics)
        accepted = sum(m["vllm:spec_decode_num_accepted_tokens_total"] for m in metrics)

        def median(hit):
            t = [s[4] / 1e6 for s in steps if (s[3] == 2) == hit]
            return st.median(t) if t else None

        summary[mode] = dict(
            requests=len(records),
            decode_tps=st.harmonic_mean(rates),
            min_tps=min(rates),
            max_tps=max(rates),
            wall_tps=sum(len(r["ids"]) for r in records)
            / sum(r["seconds"] for r in records),
            rounds=rounds,
            accepted=accepted,
            acceptance=accepted / (rounds * width),
            decode_updates=len(steps),
            reused=sum(s[3] == 2 for s in steps),
            reply_ms=median(False),
            send_only_ms=median(True),
        )
    print(json.dumps(summary, indent=2))
    (path / "results.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    check(sys.argv[1])
