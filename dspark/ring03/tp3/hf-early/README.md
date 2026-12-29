# An alternative at the second guess

The [seven-token offloaded drafter](../early.py) can offer a second continuation after one shared guess. On three GB10 Sparks and rtx5090-host's RTX 5090, it reduced verification rounds by **1.9%** across four prompts. The pooled decode measurements were 45.90 tok/s for the baseline and 45.58 tok/s for the second-guess policy. The two passes disagreed on which was faster. Keep the baseline.

The [backbone comparison](../hf-horizon/summary.json) found 116 primary-path misses at the first guess and 92 at the second in 376 baseline rounds. The follow-up compares the same seven-token backbone, fresh BF16 feedback and eight-row implementation in both arms. Both fetch the runner-up scores from the same Markov head. The alternative policy spends rows on a second guess when its estimated extra yield beats the displaced line or fork. A sibling can win only if both of its shared target draws match the canonical path. The target commits only the winning prefix.

| Prompt | Baseline rounds | Alternative rounds | Second guesses used / offered | Baseline tok/s | Alternative tok/s |
|---|---:|---:|---:|---:|---:|
| Greenhouse scene | 198 | 196 | 12 / 70 | 33.58 | 32.56 |
| Merge streams | 68 | 68 | 0 / 2 | 86.20 | 87.90 |
| Uptime report | 110 | 110 | 4 / 16 | 73.01 | 71.80 |
| Radio tower story | 376 | 364 | 18 / 142 | 35.38 | 35.51 |
| All four | 752 | 738 | 34 / 230 | 45.90 | 45.58 |

Every measured output matched the one-token target reference at temperature 1.0. The two passes repeat one seed per prompt and reverse the order. The original three prompts use 192, 192 and 256 output tokens. The additional story uses 384. Each arm accounts for 2,040 output tokens after first tokens. The baseline measured 45.41 and 46.40 tok/s. The alternative measured 44.52 and 46.70 tok/s. This diagnostic includes the RTX exchange in decode time and excludes prefill and startup. The 1,526 audited exchanges include warmups. The [memory samples](memory.json) show zero swap. All four processes exited successfully.

From the TP3 lab directory run `python -B early_report.py hf-early` to recheck. On the staged hosts, start `python -Bu hf_lab.py worker --tune`, wait for READY, then run `python -B hf_lab.py recipeearly`. After the worker and ranks exit use `python -B hf_lab.py collect NEW` and `python -B early_report.py NEW`.

[Summary](summary.json) · Rank zero (`r0-branch.json`, raw trace omitted) · [Worker journal](peer.json) · [Script hashes and pinned revisions](sources.json)
