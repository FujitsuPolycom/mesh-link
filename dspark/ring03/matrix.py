"""Matched, interleaved greedy runs on the same live verifier."""

from pathlib import Path
import subprocess as sp
import sys
import json
import statistics as stats
import os

root = Path(__file__).resolve().parent
results = Path(os.environ.get("DSPARK_RESULTS", root)).resolve()
topics = ["code", "story", "list", "long"]
order = ["local", "remote", "remote", "local"]


def run():
    results.mkdir(parents=True, exist_ok=True)
    for j, mode in enumerate(order):
        for topic in topics if j % 2 == 0 else topics[::-1]:
            name = f"trial{j}-{topic}"
            sp.run(
                [sys.executable, "-B", root / "bench.py", mode, topic, "256", name],
                check=True,
            )


def summarize():
    totals = {mode: [0, 0, 0] for mode in set(order)}
    summary = {}
    for topic in topics:
        rows = []
        for j, mode in enumerate(order):
            r = json.loads((results / f"trial{j}-{topic}.json").read_text())
            assert (r["mode"], r["topic"]) == (mode, topic)
            u = r["usage"]
            assert u["completion_tokens"] == len(r["ids"]) == 256 and not (
                u.get("prompt_tokens_details") or {}
            ).get("cached_tokens", 0)
            m = r["metrics"]
            drafts = m["vllm:spec_decode_num_drafts_total"]
            accepted = m["vllm:spec_decode_num_accepted_tokens_total"]
            assert (
                drafts > 0
                and m["vllm:spec_decode_num_draft_tokens_total"] == 5 * drafts
                and 0 <= accepted <= 5 * drafts
            )
            count = len(r["ids"]) - r["first_batch"]
            totals[mode][0] += count
            totals[mode][1] += count / r["decode_tps"]
            totals[mode][2] += r["seconds"]
            rows.append(
                dict(
                    mode=mode,
                    decode=r["decode_tps"],
                    seconds=r["seconds"],
                    ttft=r["ttft_ms"],
                    committed=1 + accepted / drafts,
                    ids=r["ids"],
                    prompt=u["prompt_tokens"],
                )
            )
        assert len({r["prompt"] for r in rows}) == 1
        result = {"prompt": rows[0]["prompt"]}
        for mode in ("local", "remote"):
            result[mode] = {
                k: [round(r[k], 4) for r in rows if r["mode"] == mode]
                for k in ("decode", "seconds", "ttft", "committed")
            }
        result["first_difference"] = [
            next(
                (
                    k
                    for k, (x, y) in enumerate(
                        zip(rows[a]["ids"], rows[b]["ids"], strict=True)
                    )
                    if x != y
                ),
                None,
            )
            for a, b in ((0, 1), (3, 2), (0, 3), (1, 2))
        ]
        result["delta_pct"] = 100 * (
            stats.mean(result["remote"]["decode"])
            / stats.mean(result["local"]["decode"])
            - 1
        )
        summary[topic] = result
        print(topic, result)
    summary["pooled"] = {
        k: dict(decode_tps=n / t, total_s=wall, end_to_end_tps=2048 / wall)
        for k, (n, t, wall) in totals.items()
    }
    print(summary["pooled"])
    (results / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if "--run" in sys.argv:
        run()
    summarize()
