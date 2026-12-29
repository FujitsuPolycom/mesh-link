# Later alternatives during sustained DSpark decoding

## Result under the original selector

**The full parity check failed.** The 37 requests included four warmups. All three ranks agreed on all the logged token decisions and the worker matched all 4,819 exchanges. The measured requests generated 13,952 tokens. Six of 22 within-group output comparisons differed. Both dispatch seeds and the 1,024-token maintenance case produced different output IDs across policies. The dispatch runs changed the proposed token or score even when the extra choices were ignored, first at absolute input positions 513 and 512. The first maintenance output difference occurred at zero-based output index 15. The [fixed-state replay](../stable-test/README.md) isolates a repeatability problem in the target. This audit intentionally exits nonzero.

Six of eight 384-token temperature-1.0 comparisons passed the complete group check. This subset covers the mystery, cache implementation and map-reading guide, two seeds each. It excludes the longest prompt. Results for this subset are descriptive. They cannot establish a speedup across the original suite.

| Policy | Decode tok/s | Through first EOS tok/s | Rounds | Tokens per round | Mean ms/round | End-to-end tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Trim | 46.55 | 46.71 | 811 | 2.83 | 60.86 | 42.72 |
| Scored | 46.23 | 46.37 | 811 | 2.83 | 61.28 | 42.51 |
| Later | 46.51 | 46.51 | 797 | 2.88 | 61.98 | 42.74 |

Later won 21 of 120 second-position forks and 9 of 41 third-position forks on these matching requests. The 14 saved rounds did not cover the higher cost per round. Later decoded at 44.50, 47.09, 51.39 and 43.73 tok/s across successive quarters. The original greedy controls returned the same IDs on both 384-token prompts, with pooled rates of 52.01 for trim and 54.56 for later. One sampled Python response hit EOS at output index 309.

During the matched sampled decodes the drafter protocol carried 7,159,160 bytes with trim and 7,167,268 with later. Both averaged 1.16 Mb/s, counting application requests and replies in both directions without Ethernet, TCP or IP overhead. The median request timer, which includes staging and distribution over RoCE, was 4.37 ms with trim and 4.33 ms with later.

The 740-token prompt took 6.54 s to the first token with trim and 6.40 s with later. The respective completion rates of 68.98 and 59.91 tok/s describe different continuations. No equal-work comparison is valid on that pair. All ranks reported zero process swap. Peak sampled rank RSS was 2,688,568 / 2,695,600 / 2,688,424 KiB. The remote worker sampled 2,395,880 KiB RSS and zero swap. The minimum sampled free device memory was 796,614,656 bytes.

The four `.py.ran` snapshots preserve the measured script bytes for the files later extended with the reference mode. Each matches the recorded digest. The remaining listed scripts ran with the same bytes as the stable trial.

## Experiment

The [long trial](../long_lab.py) tests whether two additional token choices from the RTX 5090 are worth their verification cost on three GB10s. Each rank uses the 40 target layers from DeepSeek V4.1 Flash 1214 on a three-Spark open RoCE chain. The 5090 receives only committed BF16 feedback over 1 GbE. This is an isolated single-stream lab with Hyperflare components, captured verifier forwards and Python coordination. The [pinned component revisions](../../routes/README.md) and [script hashes](lab-sha256.json) identify the local staging used. No service is installed or replaced.

* **Trim** is the [previous confidence and trimming rule](../tail-test/README.md) with shared Gumbel draws at temperature 1.0. The original 88-byte reply includes alternative first tokens.
* **Scored** uses the same rule but requests the second-best token at depths two and three and its score. One unused token slot is repurposed. The 100-byte reply fits in the existing 24-word RoCE gather after removing its sequence number. Scored ignores the new options. This isolates the cost of producing and delivering them.
* **Later** uses the same reply as scored. It can replace the original offer with two paths that agree up to the second or third guess. It uses a four-candidate line plus a two-candidate sibling, or two three-candidate lines. Both paths repeat the anchor and common prefix. The eight-row budget is unchanged. A sibling can win only when *all* target decisions through the fork agree between copies and select that sibling. The winning path alone commits history.
* **Target** draws directly from a single live row of the same eight-row graph. No proposals are requested. It checks correctness for a subset and is not a tuned target-only baseline.

The [allocator](../long_policy.py) retains lines with five or more candidates. Else it requires a first-token score of at least 0.65. It multiplies the score of each prospective alternative by the scores of earlier main-path tokens. It chooses the stronger alternative only if that product reaches both 0.08 and the second root's score, and the displaced main token scores at most 0.75. A third-position fork that displaces a fourth main guess also has to beat its cumulative score. These heuristic thresholds were fixed before this trial. Scores after the Gumbel perturbation are ranking signals. They do not estimate a calibrated survival probability.

## Long sequences

Each branch receives its own 16 pages of 128 positions, up from four pages. The harness reserves room for a final block and the next proposal within 2,048 positions. DSpark still uses its sliding window of 128 positions. Each device advances PCG64 directly to the absolute prediction position and prepares 32 positions ahead on the host. The live noise buffer retains at most seven overlap rows plus the 32 fresh rows. A full accept advances by eight even though the draft peer needs only seven draws. The [interrupted trial](../long-interrupted/README.md) documents the boundary fix and startup retry. Only a complete rerun enters the results.

The [schedule](../long_cases.py) uses four new raw prompts, two independent seeds per prompt, and 384 output tokens per request. Temperature 1.0 uses the full vocabulary without penalties or top-k/top-p filtering. The second pass reverses the policy order for each prompt. Two greedy prompts and a separate 740-token prompt with 1,024 generated tokens check other operating points. No prefix cache is reused. The file cache is not flushed. The first two sampled tasks were also touched during a prior interrupted run. These are warm workload comparisons, not guaranteed cold reads.

Decode is pooled generated tokens after the first divided by total decode wall time, including the final proposal exchange. The fixed-length test keeps running through EOS. The through-stop metric sums step times through the first EOS (token 1), including that token and charging the full final round. This retrospective calculation excludes between-step Python overhead. Quarters assign each complete round to the interval where it starts and clip excess tokens on the final step. Prefill uses the diagnostic eight-row verifier and includes draft priming. Time to first token ends when the target's first committed output is ready, before the last prefill exchange. End-to-end rates include state clearing, prompt processing, sampling setup, decode and worker-thread shutdown. Tokenization, model loading, graph capture, detokenization and HTTP are outside the timer.

## Recheck

Run `python -B long_report.py long-test` and `python -B -m unittest discover` from the TP3 directory. The audit reconstructs each offer and commit, compares rank decisions, checks every worker sequence, action, position and count, and lists output differences. The audit checks the trimmed and scoring-only traces independently of the later-fork trial.

For the staged lab, launch `python -Bu ../peer.py --seven --tree --coupled --long`, wait for READY, then use `python -B run.py long`. Wait for the worker and all three ranks to exit zero with `python -B run.py status`. Collect with `python -B collect.py NEW --branch` before another run, then run `python -B long_report.py NEW`.

[Summary](summary.json) · Rank 0 (`r0-branch.json`, raw trace omitted) · Rank 1 (`r1-branch.json`, raw trace omitted) · Rank 2 (`r2-branch.json`, raw trace omitted) · Worker (`peer.json`, raw trace omitted)
