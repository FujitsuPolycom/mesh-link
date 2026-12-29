# Tuned RTX 5090 drafting over 1 GbE

**The tuned 5090 returned 95% of decode replies within 2.97 ms with GPU read-ahead.** The complete exchange measured on the first Spark took 4.83 ms at p95. With the same tuning and no GPU read-ahead these measurements were 8.91 and 10.38 ms. The reference and read-ahead runs had identical proposals and committed prefixes on all six matched requests. The shorter tail came from removing the 32-position random-buffer upload and conversion from the request thread.

| Tuned worker | Worker median / p95, ms | Mean exchange, ms | Rounds | Output per round | Decode tok/s | Two passes | Including prefill, tok/s |
|---|---:|---:|---:|---:|---:|---|---:|
| Standard | 2.65 / 8.91 | 4.98 | 382 | 3.34 | 53.62 | 53.31, 53.94 | 49.55 |
| Ahead | 2.66 / 2.97 | 4.21 | 382 | 3.34 | 54.94 | 55.07, 54.80 | 50.67 |
| Balanced | 2.68 / 3.01 | 4.21 | 376 | 3.39 | 55.22 | 55.35, 55.09 | 50.85 |

| Task | Standard | Ahead | Balanced |
|---|---:|---:|---:|
| Greenhouse scene | 32.70 | 33.64 | 33.43 |
| Merge streams | 85.20 | 85.59 | 85.97 |
| Uptime report | 67.17 | 69.19 | 70.80 |

The selective pair won on the second root six times in 34 attempts. It saved six rounds on the report and none on the other two tasks. The extra 0.5% pooled throughput over read-ahead alone is small, and prose was slightly slower. The local prompt command defaults to read-ahead. The two-path rule and autotuning are opt-in.

## Evidence

The [untuned trial](../hf-draft/README.md) documents the workload and proposal rules. Both trials use the same pinned Core, Recipes, FlashInfer and DeepSeek V4.1 Flash 1214 checkpoint. Ranks 0–2 run on GB10s with RoCE. The remote 5090 is outside the TP fabric. All three requests ran at temperature 1.0 with fresh prompt-specific seeds. Each treatment ran twice with reversed order after one warmup group. The server did not provide a native scheduling or serving path. Rates exclude loading, tuning and graph preparation. Worker time is measured from full inbound payload receipt through sending its reply, excluding first proposals after prefill. Exchange times include the Spark's host staging and redistribution. Each variant covers 1,274 output tokens after first tokens.

All 18 measured offloaded responses matched their target-only controls. The [worker journal](peer.json) matched all 1,215 exchanges, including initialization, warmup, variant and refill status. All 21 non-warmup outputs also matched the previous run (`../hf-draft/r0-branch.json`, raw trace omitted) across tuning settings. Tuning changed some proposed tokens and boundaries. Across separate launches, untuned standard to tuned balanced measured 50.96 to 55.22 tok/s (+8.35%). Treat that as a combined result on this workload. The per-run comparisons isolate read-ahead and branching. The runs also differed in unused custom-prompt plumbing, and the untuned worker imported the same vocabulary constant before the target-only branch rule was added to that file.

The three ranks reported peak sampled RSS of 3,144,872 / 3,146,192 / 3,149,704 KiB through exit. Worker RSS sampled at 2,400,800 KiB. All four processes reported zero swap and exited successfully. The minimum sampled free Spark device memory was 2,694,393,856 bytes.

## Recheck

From the TP3 directory run `python -B hf_draft_report.py hf-draft-tuned`. To repeat on the staged hardware start `python -Bu hf_lab.py worker --tune`, wait for READY, then run `python -B hf_lab.py recipedraft` in a separate shell. Wait for all three zero exits in `python -B hf_lab.py status` and worker close. Use `python -B hf_lab.py collect NEW` then `python -B hf_draft_report.py NEW`.

[Timing summary](summary.json) · [Script and archive hashes](sources.json) · Rank 0 (`r0-branch.json`, raw trace omitted) · Rank 1 (`r1-branch.json`, raw trace omitted) · Rank 2 (`r2-branch.json`, raw trace omitted)
