# Shared sampling and variable-length proposals on three Sparks

**Temperature 1.0 reached 47.34 tok/s with shared randomness and trimming, up 18.97% from 39.80 with greedy drafts.** The seed alone lifted decode by 12.60%, then trimming added 5.65% over shared sampling. Spending the saved rows on another first-token choice gave back 4.08% relative to trimming. Each comparison below keeps target temperature fixed.

| Target | Draft policy | Pass 1 tok/s | Pass 2 tok/s | Pooled tok/s | Rounds | Live verifier rows |
|---|---|---:|---:|---:|---:|---:|
| T=1 | Uncoupled | 37.36 | 42.56 | 39.80 | 405 | 3,240 |
| T=1 | Confidence | 44.56 | 45.06 | 44.81 | 357 | 2,856 |
| T=1 | Trim | 46.68 | 48.03 | 47.34 | 357 | 2,646 |
| T=1 | Reinvest | 44.30 | 46.58 | 45.41 | 357 | 2,850 |
| Greedy | Confidence | 52.40 | 52.64 | 52.52 | 306 | 2,448 |
| Greedy | Trim | 53.81 | 54.70 | 54.25 | 306 | 2,310 |
| Greedy | Reinvest | 52.63 | 53.54 | 53.08 | 304 | 2,426 |

Trim beat uncoupled drafting on 13/16 sampled requests. On the island story the pooled rate went from 28.2 to 38.3 tok/s. On the merge-intervals prompt it slipped from 62.0 to 61.4. The two seeds produced distinct completions on all eight prompts. The new two-path fallback won on the alternate only 2/71 times at T=1. The existing three-way policy still helped, with 47 alternate wins in the trim arm. Of 67 trimmed lines with at most five candidates, excluding final rounds, the first disagreement occurred 14, 9, 20, 14 and 3 times at positions one through five respectively. Seven had no disagreement. These counts suggest testing a later fork. They do not measure how often a second choice there would win.

All 120 measured requests and eight warmups agreed across ranks. All policies returned identical IDs within each matched group. The eight measured target-only requests supplied 28 direct comparisons, all exact (16 sampled and 12 greedy). The remaining cases compare speculative policies with one another. All 3,036 exchanges matched position, length, action and sequence. This finite test does not prove distributional equivalence for other samplers, long sessions or all seeds.

All processes exited zero. Final rank RSS was 2,750,680 / 2,748,624 / 2,756,724 KiB with zero process swap. The worker sampled 2,290,000 KiB RSS with zero swap during the run. [Script hashes](lab-sha256.json) match all three live staging directories and the worker for the listed files.

One RTX 5090 on rtx5090-host drafts over 1 GbE. Three GB10s verify DeepSeek V4.1 Flash 1214 using the [existing TP3 loader](../target.py), the same RoCE decision channel and the [same pinned dependencies](../../routes/README.md) as the link trial. The standalone lab captures the forward passes in CUDA graphs. Python chooses branches, stages Engram rows, commits accepted state and coordinates exchanges. This test does not change a signed core or a managed service.

## Sampling

For temperature 1.0 each vocabulary ID gets an independent Gumbel variate at each absolute prediction position. Each Spark adds its slice to the real logits before the global maximum. The last rank excludes padded vocabulary columns. The drafter can use the same random field on its own logits. The target independently draws its token at each visited prefix. A branch can only advance if it agrees with that draw. Duplicate anchors share the same noise. A discarded tail cannot advance the random stream. This is direct target sampling with speculative guesses. It does not use a draft-to-target probability ratio.

The seed travels once in the high bits of the existing first request header. Each side creates a bounded [noise table](../tail_policy.py) from PCG64 words. It uses 23-bit midpoint uniforms and FP32 arithmetic. The full 256-position table costs 126.25 MiB on the 5090, approximately 42 MiB per Spark, plus temporary host buffers. This deliberately prioritizes reproducible draws. Table setup, prompt processing and the first token are outside the decode timer. No top-p, top-k filter, penalty, template or stop rule is applied. A sampled raw completion is only one approximation of interactive traffic.

## What changes between arms

* **Uncoupled** runs the original greedy 5090 proposals against a sampled target.
* **Confidence** also adds the target's Gumbel noise to the 5090 logits when sampling. The line versus three-path decision uses the existing confidence heuristic. Scores after perturbation serve as ranking signals, not calibrated acceptance probabilities.
* **Trim** keeps that decision and truncates linear proposals when the cumulative product of confidence scores drops below 0.10, retaining at least one candidate. The same eight-row graph processes a variable number of live positions. This is a TailSkip-inspired proxy for the lab, separate from native Auto-TailSkip and its export calibration.
* **Reinvest** uses the same cutoff. When at most five line candidates survive, it packs four main and two alternate candidates or five main and one alternate. Each path needs its own anchor. The original three-way decisions are unchanged. Only a winning path commits.
* **Target** uses one live row and no drafter with the same target sampling rule. These controls check token IDs on a subset. They are not a tuned decode baseline.

The [driver](../tail_lab.py) rotates arm order by prompt and reverses it for the second pass. Each temperature uses eight prompts twice, 64 output tokens apiece. Temperature 1.0 uses a different seed on the second pass and the same seed across arms within each comparison. Greedy repeats the same prompts. Pooled decode divides the total number of tokens after the first by total decode wall time. The target-only subset covers four prompts per temperature on pass one. Tokens beyond the requested length on the last round do not count toward throughput.

## Reproduce

From the TP3 directory on the staged lab, start `python -Bu ../peer.py --seven --tree --coupled` and wait for READY. Then run `python -B run.py tail`. Check all three exits with `python -B run.py status` and wait for the worker to close. Use `python -B collect.py NEW --branch` before another run reuses the scratch directories, then `python -B tail_report.py NEW`. For the saved results run `python -B tail_report.py tail-test` and `python -B -m unittest discover` from the parent. The audit reports any differing output IDs separately from transport or state errors.

[Summary](summary.json) · Rank 0 (`r0-branch.json`, raw trace omitted) · Rank 1 (`r1-branch.json`, raw trace omitted) · Rank 2 (`r2-branch.json`, raw trace omitted) · [Worker](peer.json)
