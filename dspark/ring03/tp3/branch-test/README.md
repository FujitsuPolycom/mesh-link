# Three-path speculative decoding on three Sparks

**Keep the linear default.** The 5090 supplied alternate continuations that the live DeepSeek 1214 TP3 verifier actually accepted. On this short story the alternatives helped on all three repeats. They shortened the useful path for predictable tasks. The history-based switch was close to linear overall.

| Prompt | Linear tok/s | Always branch tok/s | History switch tok/s | Alternate wins when always branching |
| --- | ---: | ---: | ---: | ---: |
| Story | 25.11 | 27.72 | 25.81 | 27 / 111 |
| Counting | 87.99 | 37.45 | 85.71 | 0 / 105 |
| Code | 96.46 | 38.21 | 95.49 | 0 / 81 |
| Log summary | 33.50 | 34.45 | 31.86 | 12 / 72 |
| Pooled | 46.18 | 34.11 | 45.85 | 39 / 369 |

Each prompt had three runs per policy, with rotated order. Decode rates divide generated tokens after the first by total decode time. The 36 measured requests generated 2,952 tokens. All nine runs of each prompt produced identical IDs, including transitions onto alternate branches. All three ranks agreed. Every copy of the anchor had the same greedy target choice. Each prompt is a single example, so differences here cannot establish a general speedup for a task category. The test used Engram read-ahead in every arm.

## What executed

One DSpark backbone on rtx5090-host's RTX 5090 computed seven positions. For a fork it took three different first choices and applied the Markov head separately to extend each. This uses one set of model weights. A fork reply included 11 IDs and a sequence number, 48 bytes total. The input and accepted feedback stayed in BF16. Median worker processing across the trace was 2.18 ms for ordinary requests and 2.32 ms for forks.

The [verifier](../branch_lab.py) uses two standard Hyperflare CUDA graphs with the same weights. The linear graph verifies one anchor and seven candidates. The second verifies three independent paths of lengths 3, 3 and 2 in one eight-row pass. The three copies of the anchor leave five candidate positions. Each path has its own attention window, compressed pages and Engram history copied from the committed prefix. Only the selected branch commits new rows. The correction or bonus comes from the target. A mismatch between duplicate root decisions disqualifies an alternate. The history policy tries a fork after two early stops in three rounds and switches back to linear after consuming a full short path.

This is a packed greedy prototype. It does not yet share the anchor computation with a native tree mask, sample stochastically, or run three different models. One 5090 served one TP3 verifier over 1 GbE. No change was made to managed serving or upstream source.

## Evidence

[Summary](summary.json) ? Rank 0 (`r0-branch.json`, raw trace omitted) ? Rank 1 (`r1-branch.json`, raw trace omitted) ? Rank 2 (`r2-branch.json`, raw trace omitted) ? [5090 trace](peer.json)

From the parent directory, run `python -B branch_report.py` and `python -B -m unittest test_branches test_policy`. The report checks all 1,226 feedback exchanges including two warmups, rank agreement, every selected path, committed prefix and position. For a new live run on the existing lab, start `python -Bu ../peer.py --seven --tree`, wait for READY, then run `python -B run.py branch`. Wait for three zero exit codes with `python -B run.py status`. Collect with `python -B collect.py NEW --branch` and call `branch_report.audit("NEW")` to analyze the fresh results.
