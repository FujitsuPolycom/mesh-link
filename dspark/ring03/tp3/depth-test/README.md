# TP3 verification depth and Engram read timing

The three GB10 Sparks run the same DeepSeek 1214 verifier from the [TP3 diagnostic](../README.md). One 5090 on rtx5090-host returns seven greedy candidate IDs over 1 GbE for each request. This experiment changes how many the target verifies. The 5090 always calculates seven. The Sparks capture four and eight rows against the same weights and cache, using one preparation session before freezing kernel choices. Each graph includes one anchor. An early attempt to freeze the first session before preparing the smaller graph failed before serving any requests.

The [policy](../policy.py) starts at seven, then verifies three when at least two of the last three rounds accepted at most two candidates. History starts empty on each request. The entire target prefix is preserved when switching shapes. Each commit checks the last three Engram tokens. All prompts run as a single active request, generated to fixed length without honoring EOS. This diagnostic uses Python coordination and local NVMe. It does not compare against the TP4 server or qualify a production default.

## Depth trial

Rates are generated tokens after the first divided by decode wall time. These are pooled across the second and third measurements of each workload, dropping the initial pass because Engram read times fell sharply. The cache was not flushed. The [audit](report.json) also reports all three passes, in order, and per-phase medians. All three modes use the same prompt and output budget, with their order rotated. The three powers-of-two warmups are excluded.

| Workload | Seven proposals | Three proposals | Adaptive |
| --- | ---: | ---: | ---: |
| Story | 25.23 | 29.56 | 31.78 |
| Counting | 93.23 | 57.91 | 94.95 |
| Code | 90.58 | 57.28 | 88.58 |
| Log summary | 36.78 | 38.01 | 36.7 |
| Pooled | 51.16 | 44.93 | 56.04 |

The counting and code runs produced identical IDs in every mode. The story had two different continuations and the summary had three. Different verification shapes can change the numerical path. These measurements cannot isolate that effect from changes in rejection depth. In the first recording, the trace for the final prefill chunk retained the full growing output list. The validator checks this against independently reconstructed decode steps. Subsequent recordings copy the one-token output instead.

Recompute with python -B depth_report.py depth-test in the parent directory. Each of the three rank logs, per-step traces and the peer sequence are included. python -B -m unittest test_policy checks history transitions and invalid observations.
