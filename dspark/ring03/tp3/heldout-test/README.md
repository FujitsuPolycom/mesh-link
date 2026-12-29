# Confidence-based branching on eight new prompts

The unchanged eight-row rule improved pooled greedy decode from **36.53 to 40.83 tok/s (+11.78%)** on the three-Spark DeepSeek 1214 diagnostic with one 5090 drafting over 1 GbE. The linear and confidence runs returned the same 64 output IDs in **16 of 16 pairs**. Both passes improved. The first went from 36.60 to 39.76 tok/s and the second from 36.46 to 41.96 tok/s.

| Prompt | Linear tok/s | Confidence tok/s | Change | Alternate wins / forks |
| --- | ---: | ---: | ---: | ---: |
| Island story | 20.47 | 24.75 | +20.9% | 16 / 58 |
| Warehouse story | 21.00 | 28.67 | +36.5% | 18 / 42 |
| Merge intervals | 66.62 | 66.15 | ?0.7% | 0 / 2 |
| Circular queue | 84.37 | 80.92 | ?4.1% | 0 / 0 |
| Sensor summary | 37.69 | 40.96 | +8.7% | 6 / 16 |
| Meeting notes | 23.09 | 23.91 | +3.5% | 2 / 26 |
| Square table | 75.26 | 72.86 | ?3.2% | 0 / 0 |
| Letter sequence | 79.73 | 75.82 | ?4.9% | 0 / 0 |

The [initial policy comparison](../confidence-test/README.md) used four familiar prompts. We then ran eight [new prompts](../fresh_prompts.py) with the same selector and cost assumptions. There were two passes with reversed ordering per prompt, 32 measured requests and three warmups. The rate divides total generated tokens after the first by total decode wall time. The slower story prompts account for more elapsed time and have more influence on that result. The two stories are examples, not a general estimate of writing speed.

## Why it helped

The verifier issued 306 rounds with confidence versus 332 with linear. When the selector forked, the main path missed the first token on 96 of 144 rounds. Alternate paths rescued 42 of these misses. When it stayed linear, the main path missed on 24 of 162 rounds. All duplicated anchor choices agreed. The 5090 still prepared alternatives and scores even on rounds that stayed linear. Median worker time was 2.55 ms for a scored request versus 2.16 ms for an ordinary one. That extra work is a cost on predictable prompts.

The smaller four-row graph is excluded here because of token differences in the first experiment. The test uses a single DSpark model, greedy acceptance, fixed-length responses and a diagnostic Python scheduler. The rule remains experimental. Neither a production default nor the managed serving stack changed.

## Recheck

[Aggregate data](summary.json) ? Rank 0 (`r0-branch.json`, raw trace omitted) ? Rank 1 (`r1-branch.json`, raw trace omitted) ? Rank 2 (`r2-branch.json`, raw trace omitted) ? [5090 trace](peer.json)

From the parent folder run `python -B heldout_report.py` to check the saved evidence. It checks all 834 exchanges including warmups, the selector, rank agreement, the target's decisions at each position and the outputs. For a fresh run in this staged lab start `python -Bu ../peer.py --seven --tree`, wait for READY and run `python -B run.py holdout` on workstation. Wait for all ranks to report zero exit status. Run `python -B collect.py NEW --branch` and call `heldout_report.audit("NEW")` to analyze the new directory. Use a fresh peer and `run.py confidence` to run the original comparison.
