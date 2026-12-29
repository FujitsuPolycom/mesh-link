# Live DSpark decoding with deterministic cutoff selection

**Pooled decode rose 3.16% from 56.46 to 58.24 tok/s.** Both implementations used 917 verification rounds. Mean round time fell from 69.10 to 66.98 ms. Five of six pairs improved. This is a comparison with our stable PyTorch reference in the standalone lab. The limited prompt set reuses the previous seeds and gives the long, structured maintenance response more weight than either dispatch response.

| Workload | Dense decode | Fast decode | Dense prefill | Fast prefill | Dense end to end | Fast end to end |
|---|---:|---:|---:|---:|---:|---:|
| Dispatch | 49.27 | 50.14 | 113.44 | 116.69 | 33.54 | 34.24 |
| Maintenance | 63.38 | 66.27 | 113.33 | 117.51 | 45.17 | 47.11 |
| Pooled | 56.46 | 58.24 | 113.39 | 117.07 | 39.32 | 40.58 |

All rates are tokens per second. Median time to first token across policies on maintenance fell from 6.52 s to 6.28 s. Application traffic on the 1 GbE link averaged 1.45 Mb/s over the six fast decodes. That count includes request and reply contents and excludes network headers.

| Seed | Policy | Dense tok/s | Fast tok/s | First selector | Rounds each |
|---|---|---:|---:|---|---:|
| 4702 | Later | 49.03 | 47.13 | Fast | 120 |
| 4702 | Trim | 47.61 | 50.62 | Dense | 122 |
| 4802 | Trim | 50.94 | 50.99 | Fast | 113 |
| 4802 | Later | 49.60 | 52.08 | Dense | 113 |
| 7138 | Trim | 62.35 | 66.04 | Dense | 226 |
| 7138 | Later | 64.45 | 66.50 | Fast | 223 |

The first dispatch pair regressed by 3.9%. Time outside the vote and draft exchange rose by 1.95 ms per round there. The test does not isolate the cause. The two dispatch pairs that ran fast second showed larger gains than those running fast first. The maintenance workload improved in both orders, but each policy used only one order per seed. The 66.50 tok/s run reached 54.88, 64.12, 80.02 and 72.34 tok/s across output quarters. These are fixed-length single-request observations, not deployment forecasts.

## Correctness

All 12 measured speculative outputs matched their live target-only controls and the prior reference outputs, including every token of the four 1,024-token speculative completions. All six pairs had identical verification decisions, candidate histories and committed tokens. All ranks agreed and all 2,688 worker exchanges matched. Including warmups, 572,844 active row checks across the three ranks found zero score or coverage failures. The deterministic paths changed 158,061 native position lists at score ties.

All processes exited zero. Including closeout, the peak sampled rank RSS values were 3,010,516 / 3,003,656 / 3,017,768 KiB. The worker sampled 2,395,796 KiB RSS. All four processes reported zero swap. The minimum sampled free device memory across Sparks was 1,100,775,424 bytes.

## Method

This is a single-request, temperature-1.0 Hyperflare component experiment. Three GB10s run the DeepSeek V4.1 Flash 1214 target on an open RoCE chain. The 5090 on rtx5090-host drafts over 1 GbE. The lab loads both selector implementations at the same time and runs them against the same weights, graph geometry, seeded Gumbel draws, Engram staging and draft policy. Each policy gets its own comparison. The only change within each pair is the implementation of deterministic history selection. The GPU-only [fixed-history comparison](../fast-proof/README.md) measures that effect separately.

* **Dense** uses the [PyTorch reference](../stable_index.py) to sort the whole visible history with ties resolved by earlier position.
* **Fast** uses the [Triton cutoff path](../fast_index.py), with the same BF16 batched matrix multiplication and ordered head accumulation. It retains the original native selector and derives a deterministic selection using the original cutoff. Both implementations check the scores and candidate coverage.
* **Trim** and **later** refer to the [two proposal policies](../long-test/README.md). Each appears once per selector per seed. The first selector alternates across the two dispatch seeds for each policy. The single maintenance seed uses dense first for trim and fast first for later. The fast target also runs once without a drafter for each prompt and seed, using one live row as a correctness check.

The measured requests use the two 417-token dispatch prompts (same text, different seeds) with 384 tokens each and the 740-token maintenance prompt with 1,024 tokens. Each output length is fixed. The benchmark uses raw completions, with no top-k or top-p filter, chat template or penalties. No prefix cache is carried between requests and OS caches are not flushed. The model, weights and kernels use the same local NVMe staging and [component revisions](../../routes/README.md) as the previous lab. This test makes no installation, signed-core, or production serving change.

Decode is total generated tokens after the first divided by total decode wall time. Prefill includes draft priming. Time to first token ends when the first target token is available. End-to-end timing includes prefill, decode, request state and noise setup, and closing the random-buffer thread. It excludes graph preparation, tokenization, text conversion and HTTP. The vote interval includes outstanding GPU work. The exchange timer includes host staging and redistribution across the Sparks. The remainder is all other time, including Engram staging, commits and loop overhead. No one of those timers measures raw network latency.

## Reproduce and audit

From the TP3 directory run `python -B fast_report.py` and `python -B -m unittest discover`. The audit requires exact output IDs against the saved dense reference and live target-only generation, identical decisions within each pair, the scheduled order, valid per-rank selection checks and a matching worker journal. The full result includes individual paired timings and per-quarter decode rates.

On the staged lab start `python -Bu ../peer.py --seven --tree --coupled --long`, wait for READY and run `python -B run.py fastlive`. Wait for all three ranks and the draft worker to exit zero. Check `python -B run.py status`, then `python -B collect.py NEW --branch` before the staging directories are reused. Call `audit("NEW")` from [fast_report.py](../fast_report.py). The [hashes](lab-sha256.json) identify the scripts checked against the four live staging directories.

[Summary](summary.json) · Rank 0 (`r0-branch.json`, raw trace omitted) · Rank 1 (`r1-branch.json`, raw trace omitted) · Rank 2 (`r2-branch.json`, raw trace omitted) · [Worker journal](peer.json)
