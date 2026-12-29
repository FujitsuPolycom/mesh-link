# Overlapping DSpark and varying the target width on three Sparks

**Keep fresh seven-token drafts and eight-row verification for this workload.** The RTX 5090 cut its median response time from 2.59 to 1.00 ms by computing the draft backbone during target verification. With less information available to that backbone, each target pass produced 2.14 tokens on average, down from 3.39. The extra verification rounds outweighed the shorter wait.

## Overlap on the 5090

All three variants used the same seven-token Markov walk, position-coupled temperature-1.0 draws and eight-row allocation rule. Each matched the same target-only output token for token in all six measured requests. The exchange includes host staging, TCP and distribution on the Sparks. The worker timer starts with a complete input payload. Both exclude the first handoff and the terminal step needs no further proposal.

| RTX work | Mean exchange | Median worker | Rounds | Tokens per round | Decode tok/s | Two passes |
|---|---:|---:|---:|---:|---:|---:|
| Fresh feedback | 3.74 ms | 2.59 ms | 376 | 3.39 | 54.60 | 53.28, 56.00 |
| Prepare every possible accepted prefix | 2.04 ms | 1.00 ms | 594 | 2.14 | 36.01 | 35.11, 36.97 |
| Use precomputation only after zero accepted drafts | 3.35 ms | 2.60 ms | 394 | 3.23 | 52.49 | 51.84, 53.15 |

The [worker](../horizon_worker.py) commits the original BF16 features from accepted inputs only. After replying, it enumerates the pending token and every prefix of each offered path. Each prefix gets an isolated 15-position DSpark forward with the remaining positions masked. The 5090 retains seven base logits vectors per outcome. After the target supplies the winning branch, count and correction or bonus token, the Markov head finishes the selected proposal. The other forecasts never enter the committed cache. All 588 noninitial lookups had an entry. The median background time per decode reply was 10.82 ms and p95 was 15.43 ms. This measures work on the worker clock. It does not establish a synchronized cross-machine GPU timeline.

The worker prepared 3,732 candidate prefixes for 588 decisions. For every decision, the recorded background duration was shorter than the corresponding Spark round before its next exchange. The smallest difference was 36.53 ms. With the fresh baseline's output and work held fixed, subtracting every measured decode exchange would give an estimated 58.05 tok/s. Reaching 100 tok/s at the measured baseline round time would require 6.21 output tokens per round.

The [DPara paper](https://arxiv.org/pdf/2609.27396) trains a backbone for multiple unverified anchors and shares work across the possible prefixes. This diagnostic reuses the unmodified DeepSeek weights and evaluates each prefix separately. The checkpoint specifies a five-position draft block and targets layers 37, 38 and 39 of 40. The seven- and fifteen-position proposals extend beyond that checkpoint setting. The poor yield here cannot establish the result for a trained multi-anchor model.

## Width and branch allocation

The [allocator](../horizon.py) scores a line against a second root with its own continuation. It charges the fork for the repeated anchor, ranks candidate shapes using cumulative perturbed draft probabilities and uses fixed, prospective relative costs of 1.00, 1.09 and 1.18, plus 0.045 for a fork. These scores are heuristics. The fixed-width variants provide a comparison with the same 15-position backbone and the same branch rule.

| Physical rows | Rounds | Tokens per round | Mean round | Matched fixed eight-row control | Matched same-width control |
|---|---:|---:|---:|---:|---:|
| 8 | 450 | 2.83 | 65.97 ms | 6/6 | 6/6 |
| 12 | 524 | 2.43 | 81.53 ms | 0/6 | 6/6 |
| 16 | 528 | 2.41 | 92.99 ms | 0/6 | 6/6 |
| Adaptive | 434 | 2.94 | 67.77 ms | 2/6 | 6/6 |

The adaptive run spent 360 rounds at 8 rows, 64 at 12 and 10 at 16. Its two matches to the fixed eight-row reference were both prose runs, which stayed at eight throughout. The wider runs changed the target continuation. Their timings describe work performed on different outputs and cannot establish an equivalent-output speedup. Comparing the 15-position draft capped at eight rows to fresh seven-token drafting also changes the allocation rule.

## Where the different tokens come from

The [one-token replay](../shape_trial.py) disconnected the drafter and evaluated 14 controls for 2,464 output tokens. For adaptive trials it replayed the recorded physical width for every emitted token. All 49 speculative completions, including seven warmups, matched these controls across 9,184 output IDs. Eighteen differed from the fixed eight-row reference, including two warmups. All three original ranks exited 1 after recording their final results because the fixed-reference check caught these differences. All three independent replay ranks exited 0.

At the first warmup difference, position 20, the [fixed-prefix probe](../hf-shape/summary.json) restored all continuation state and pages before each of 36 evaluations per rank. With the same state and width, a single live token, a line, a fork and a repeat had identical first-row logits on all three ranks. With a 12-row history, the eight-row pass scored token 1999 above token 29 after sampling noise (24.9277 vs 24.4021). The 12-row pass reversed that order (24.7787 vs 24.7812). The noise values were identical. Both the graph that built the history and the graph evaluating the pending token affected the result. The exact operator responsible for the cross-width changes remains unidentified.

## Scope and recheck

The local diagnostic uses DeepSeek V4.1 Flash 1214 on three GB10s connected over RoCE and rtx5090-host's RTX 5090 on 1 GbE. It uses a single request, 128-row prefill, fixed output budgets, a diagnostic Gumbel sampler and Python coordination. This is outside native Helios serving. The [prompts](../draft_cases.py) cover prose, code and an uptime report at 192, 192 and 256 generated tokens. Each prompt has one seed. The second pass reverses policy order. Pooled decode divides 1,274 tokens after the first token of each request by their summed decode time. Repeated passes measure timing spread on the same token streams.

The main run sampled up to 3,328,312 / 3,318,592 / 3,331,960 KiB RSS on the three ranks and 2,729,660 KiB at worker close. The smallest sampled free device allocation was 1,273,475,072 bytes. All sampled swap values were zero. The capture failure (`capture-check/r0-native.log`, raw log omitted) records the per-request page table that required expanding the selector's request IDs for the diagnostic checker.

Run from the TP3 directory. The first command deliberately returns a nonzero status after reconciling 3,430 exchanges because of the fixed-width mismatch. The second checks all independent same-width references.

```powershell
python -B horizon_report.py hf-horizon
python -B shape_report.py hf-shape
```

For a fresh run on the staged lab hosts, start `python -Bu hf_lab.py worker --tune --horizon`, wait for READY, then run `python -B hf_lab.py recipehorizon`. Wait for all ranks and the worker to exit and collect with `python -B hf_lab.py collect NEW`. The fixed-prefix diagnostic reads the archived rank-zero trial in this directory. Run `python -B hf_lab.py recipeshape` without the worker, then `python -B hf_lab.py controls NEW-CONTROL` after all three ranks exit. The saved source manifests distinguish the versions used in each test. Files ending in `.ran` preserve tested scripts that differ from the working copies.

[Summary](summary.json) · Worker trace (`peer.json`, raw trace omitted) · Rank zero (`r0-branch.json`, raw trace omitted) · [Pinned sources](sources.json) · [Control sources](../hf-shape/sources.json)
