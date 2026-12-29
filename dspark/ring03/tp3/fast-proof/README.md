# Faster deterministic history selection on three GB10s

The dense [reference](../stable_index.py) recomputes scores and sorts every logical position. The [experimental implementation](../fast_index.py) instead uses the lowest recomputed score among the native selector's 512 IDs as the cutoff. Every position with a higher score must survive. At the cutoff, a prefix count fills the remaining slots in increasing logical position order. A second prefix count emits all retained positions in that same order. For lengths up to 512, the output is the live prefix with padding. Those rows skip head summation and selection, though the graph still unpacks keys and executes the matrix multiply.

This is a lab extension to the existing selector. The original FlashInfer operation still runs. Three Triton kernels handle unpacking, ordered accumulation and deterministic selection. The PyTorch BF16 batched matrix multiply from the reference stays in place. A version using a Triton dot instead changed four synthetic scores, even though the selected IDs matched, so it was dropped. The retained implementation is bounded to the eight-row DeepSeek 1214 lab and valid, fully allocated page tables of 16 pages of 64 or 128 keys. It requires all visible positions to be eligible. The probe checks that assumption on candidate-indexed layers.

## Validation

The [synthetic test](../fast_smoke.py) on spark-0 checked 82,060 scores above the 512-position limit, plus the selected positions on full, partial, empty, exact-cutoff and all-tied rows. It exercised both page sizes, random page permutations, invalid native ordering and a deliberately altered candidate list. Scores and logical IDs matched the reference. Run the script with the same PyTorch and Triton stack as the staged Spark lab.

The [fixed-history test](../fast_probe.py) uses the saved 740-token prompt and 1,024 target tokens. It runs the reference and candidate side by side on every block and compares both the selected IDs and validity flags. The full 221 blocks covered 14,109 active row selections per Spark, including the four-row final block. No score checks, coverage checks or ID comparisons failed. At 18 checkpoints the probe saved all continuation rows and KV pages and restored them before each timed forward. On every rank the four replays per method at each checkpoint matched the combined check's live logits and feedback exactly.

| Rank | Dense mean ms | Faster mean ms | Mean saved ms | Range of checkpoint savings, ms |
|---|---:|---:|---:|---:|
| 0 | 62.90 | 60.72 | 2.18 | 1.57–2.71 |
| 1 | 62.89 | 60.72 | 2.17 | 1.47–2.74 |
| 2 | 62.90 | 60.72 | 2.18 | 1.56–2.75 |

The candidate was faster at all 18 checkpoints on each rank. These are CUDA event times for the captured verifier forward, including input history copy and multi-rank work. They exclude NVMe staging, snapshot restore, commits, sampling and the 5090 exchange. Ranks take part in the same collective, so the three rows are correlated. All ranks exited zero, with closing RSS of 2,821,380 / 2,814,184 / 2,826,596 KiB and no process swap.

From the TP3 directory, run `python -B fast_report.py --replay-only` to audit saved evidence. For a new staged run use `python -B run.py fastproof`, verify all three exits with `python -B run.py status`, then `python -B collect.py NEW --repeat`. Run `replay("NEW")` from [fast_report.py](../fast_report.py). No draft worker participates in this test.

[Summary](summary.json) · [Rank 0](r0-index-probe.json) · [Rank 1](r1-index-probe.json) · [Rank 2](r2-index-probe.json) · [Live study](../fast-live/README.md)
