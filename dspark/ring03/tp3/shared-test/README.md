# One anchor for seven candidates

The TP3 shared-anchor prototype returned the same 64 output IDs as the linear control on all 16 paired requests. The forced tree also matched the 32-token powers-of-two and 24-token long-context controls. The latter prompt crossed the 128-position window. These runs used one DeepSeek 1214 verifier on three physical Sparks and a single 5090 on 1 GbE.

| Shape | Pooled decode tok/s | Verification rounds | Median fork time |
| --- | ---: | ---: | ---: |
| Linear | 37.53 | 332 | ? |
| Confidence, repeated anchor | 41.65 | 306 | 75.88 ms |
| Confidence, shared anchor | 40.14 | 302 | 82.23 ms |

The new slots extended 12 winner paths across 140 fork rounds. The extra work per fork outweighed the four rounds saved. Throughput fell 3.6% relative to the repeated-anchor confidence policy. The shared layout remains an experimental option.

## What changed

The old layout represented the three paths as R A1 A2, R B1 B2 and R C1. The new eight-row verifier contains R A1 A2 A3 B1 B2 C1 C2. R is the already accepted anchor. The 5090 already sent the extra candidates. The policy and packet stay the same. The shared version uses the previous confidence selector unchanged to isolate the layout comparison.

[shared.py](../shared.py) redirects suffix attention to the anchor's staged window record. The other two paths start a position later, with Engram history shifted by the anchor. At the four compressed KV sources, the lab creates ten logical rows for the existing per-path compression operators so each branch gets the proper pair alignment, pending state and private cache writes. The decoder's attention queries, experts and vocabulary head still process eight rows. When an alternate wins, the harness copies its state back, commits the anchor window and returns feedback only for the winning rows. Alternate commits covered 12 even and 26 odd anchor positions.

The [report](report.json) includes the eight original holdout prompts with two runs per mode, reversing the order on the second pass. The repeated-anchor baseline was in the middle in both orders, so its position was not fully counterbalanced. This is a standalone CUDA graph diagnostic. Use `python -B compact_report.py` in the parent directory to audit all three ranks, the worker exchange records and accepted paths. For a new run, start the existing lab's seven-slot 5090 peer with `--tree` and use `python -B run.py shared`, followed by `python -B collect.py NEW --branch` when the ranks exit. Run `compact_report.audit("NEW")` on the result.
