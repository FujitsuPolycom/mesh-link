# Read intermediate DeepSeek states on a 5090

Three GB10 Sparks replay the eight-row baseline (`../hf-early/r0-branch.json`, raw trace omitted) for DeepSeek V4.1 Flash 1214. Rank zero sends the intermediate hidden state for each row to rtx5090-host's RTX 5090 as the target graph continues. The 5090 applies the checkpoint's frozen vocabulary matrix and the original position-specific temperature-one draws. The readout is observational. It has no influence on acceptance or target state. The 5090 runs the vocabulary projection alone in these measurements.

The sample contains 1,024 generated tokens across four prompts. The 376 verification rounds include 2,790 live rows counting alternatives. Four final rounds have no next-round work. The fifth, 32-token warmup prompt is excluded. Each run used the same tokens and seeds. The runs test different instrumentation on the same inputs.

| Layer boundary | First target draw, out of 376 | Exact next-round decision, out of 372 | Exact decision returned early | Median GPU time remaining at tap | Median transfer and scoring |
|---|---:|---:|---:|---:|---:|
| 12 | 1 | 1 | 1 | 34.79 ms | 2.62 ms |
| 20 | 6 | 2 | 2 | 24.61 ms | 2.65 ms |
| 28 | 24 | 7 | 7 | 15.16 ms | 2.65 ms |
| 36 | 168 | 73 | 72 | 5.57 ms | 2.65 ms |
| 39 | 252 | 157 | 109 | 3.14 ms | 2.70 ms |
| 40, control | 376 | 372 | 0 | 0 ms | 2.62 ms |

An exact decision identifies the winning path, consumed prefix length and pending correction or bonus token. The original first draft agreed with the first target draw in 233 of 376 rounds. The layer-40 control reproduced all 2,790 live sampled and greedy choices. The early readouts did not have access to the target decisions. Accuracy on a token that the target is already verifying does not measure draft acceptance on the next block.

The [instrumented replay](../lens_trial.py) follows the recipe's boundary numbering. At the input to layer 12, for example, blocks 0 through 11 have produced the state. For a deferred residual the tap publishes after the receiving layer materializes it. Every measured boundary used its four-stream mixer and the checkpoint's final normalization. Each payload is eight 5,120-element BF16 rows, or 80 KiB, on 1 GbE. An ordered sequence tag checks buffer reuse. Early means that rank zero had the response while its GPU completion event was still pending. CUDA time remaining starts at the tap event. Host exchange time begins at send and excludes waiting behind other readouts.

The [denser sweep](../hf-focus/summary.json) also measures layers 32, 34 and 38. Subtracting a running mean of earlier anchor logits in the same request reduced layer-36 first-token matches from 168 to 125. The outcome ranking enumerates valid paths and ranks them by products of softmax scores after perturbation. It uses only the top five predictions per row. It is a heuristic for ranking possible decisions, with no calibration guarantee. The ranking is offline in the denser sweep. Contention between readouts can change arrival times.

## Isolated layer 38

In the [single-tap replay](../hf-late/summary.json), rank zero ranked potential outcomes immediately on receipt. The ranker finished before GPU completion in all 372 nonterminal rounds. The shortlist contained the actual next decision in 118 rounds with one choice, 171 with two, 236 with four and 282 with eight. Median GPU time remaining at the tap was 4.36 ms. The median exchange took 2.78 ms. The median host wait for GPU completion after ranking was **1.58 ms**, including synchronization overhead. Only 38 of 372 rounds had both the correct outcome in the top four and at least 2 ms of observed wait left. These measurements do not include running the drafter for any shortlisted outcome. The readout and ranking alone do not establish a speed gain.

For rechecking, run `python -B lens_report.py hf-lens`, `python -B lens_report.py hf-focus` and `python -B lens_report.py hf-late` from the TP3 lab directory. Each run folder contains its own source manifest, three rank traces, process exits and 5090 journal. The manifests pin the checkpoint and previously staged source archives. The files ending in `.ran` retain tested versions of scripts since changed. These are Python-coordinated CUDA graph diagnostics. No native serving throughput or speedup was measured.

[Results](summary.json) · [Source hashes](sources.json) · Rank 0 (`r0-branch.json`, raw trace omitted) · RTX journal (`peer.json`, raw trace omitted)
