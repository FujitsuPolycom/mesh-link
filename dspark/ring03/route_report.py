"""Audit the two NICs from TP4 DSpark traces and compute request and step statistics."""

import csv
import json
from statistics import median, harmonic_mean
from routes import out, modes


def summarize():
    worker = json.loads((out / "worker.json").read_text())
    summary = {}
    for workload, n, tokens in [("fixed", 6, 384), ("mix", 6, 192)]:
        runs = [
            json.loads(p.read_text()) for p in sorted(out.glob(workload + "*.json"))
        ]
        assert len(runs) == 3 * n
        block = {"sequences": len(set(tuple(r["ids"]) for r in runs))}
        for mode in modes:
            records = [r for r in runs if r["mode"] == mode]
            assert len(records) == n
            rounds = accepted = 0
            rates = []
            for r in records:
                assert len(r["ids"]) == tokens and r["first_batch"] == 1
                assert not (r["usage"].get("prompt_tokens_details") or {}).get(
                    "cached_tokens", 0
                )
                m = r["metrics"]
                d = m["vllm:spec_decode_num_drafts_total"]
                assert d > 0 and m["vllm:spec_decode_num_draft_tokens_total"] == 7 * d
                rounds += d
                accepted += m["vllm:spec_decode_num_accepted_tokens_total"]
                rates.append(r["decode_tps"])
            block[mode] = dict(
                tps=harmonic_mean(rates),
                rate_range=[min(rates), max(rates)],
                wall_tps=n * tokens / sum(r["seconds"] for r in records),
                rounds=rounds,
                ms_per_round=1000 * (tokens - 1) * n / harmonic_mean(rates) / rounds,
                accepted=accepted,
                acceptance=accepted / (7 * rounds),
            )
        summary[workload] = block
    for mode, ip in [("remote", "192.0.2.10"), ("direct", "198.51.100.1")]:
        gpu = [s for s in worker if s[-1] == ip]
        rows = list(csv.reader((out / (mode + ".csv")).read_text().splitlines()))
        assert 0 <= len(gpu) - len(rows) < 100
        groups = []
        for i, (client, peer) in enumerate(zip(rows, gpu), 1):
            sid, label, first, count, kind, ns = client
            assert label == mode and int(kind) == 0 and int(sid) == peer[0] == i
            count, first = int(count), int(first)
            assert peer[1] == first + max(0, count - 128) and peer[2] == min(128, count)
            if first == 0:
                groups.append([])
            groups[-1].append((count, int(ns) / 1e6, peer[3] / 1e6))
        assert len(groups) == 14
        for name, subset in [("fixed", groups[1:7]), ("mix", groups[7:13])]:
            decode = [t for g in subset for t in g[1:]]
            full = [t for t in decode if t[0] == 8]
            summary[name][mode].update(
                updates=len(decode),
                full=len(full),
                median_full_ms=median(t[1] for t in full),
                worker_full_ms=median(t[2] for t in full),
                median_full_outside_worker_ms=median(t[1] - t[2] for t in full),
            )
    for row in summary.values():
        row["direct_vs_lan_pct"] = 100 * (
            row["direct"]["tps"] / row["remote"]["tps"] - 1
        )
        row["direct_vs_local_pct"] = 100 * (
            row["direct"]["tps"] / row["local"]["tps"] - 1
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    summarize()
