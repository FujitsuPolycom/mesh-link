# Choosing between depth and breadth on three Sparks

## Four-prompt comparison

The eight-row confidence policy returned exactly the same output IDs as linear drafting on **16 of 16 matched requests**. The table reports pooled decode tokens per second for each of four greedy policies. The same prompts ran four times per policy, rotating the order. There were 64 timed requests and three excluded warmups. Prefill time and the first output token are excluded. Compare only within this lab.

| Prompt | Linear | Recent acceptance | Confidence | Confidence plus four-row option |
| --- | ---: | ---: | ---: | ---: |
| Story | 24.74 | 25.52 | 29.13 | 28.67 |
| Counting | 86.75 | 88.73 | 86.02 | 86.88 |
| Code | 97.93 | 95.16 | 95.99 | 94.10 |
| Log summary | 34.20 | 31.63 | 37.51 | 44.18 |
| Pooled | 46.09 | 45.77 | **50.53** | 52.20 |

The hybrid arm changed the story and summary on every repeat. It matched the linear baseline on only eight of 16 requests, so its speed does not establish a same-output gain. The history-based policy matched all 16. The confidence-only policy selected branches in 136 of 320 rounds. Alternates won 40 times. In those 136 rounds, the top draft token agreed with the verifier on 50% of first positions. On the 184 rounds kept linear, agreement was 95.7%. The selector never branched on this code or list prompt.

## Decision rule

The RTX 5090 runs a single DeepSeek 1214 DSpark backbone. A scored reply carries an int32 sequence, eleven int32 IDs and ten FP32 probabilities (88 bytes). The seven main-path probabilities come from a softmax over logits after the Markov bias, conditional on previous greedy proposals. The remaining three values are two alternate root probabilities and one continuation probability for the runner-up. No target logits enter the decision.

The [selector](../branches.py) estimates the probability of reaching a candidate by multiplying the conditional probabilities along its path. It sums those reach probabilities and adds one for the guaranteed target token. It divides by earlier median step times of 83.59 ms for a line, 77.21 ms for a fork and, in the hybrid only, 69.51 ms for a shorter line. These are heuristics fixed before testing, without training or tuning on the new prompts.

Both eight-row shapes use the [same verifier](../branch_lab.py) and exactly the same commit rules as the [previous experiment](../branch-test/README.md). The linear shape verifies seven successive candidates. The fork repeats the anchor three times and verifies paths with two, two and one candidate respectively. The winner alone updates attention and Engram history. The additional scoring computation is included in the timing. Median RTX worker time across this trace was 2.20 ms for plain responses and 2.57 ms for scored responses.

[Summary](summary.json) ? Rank 0 trace (`r0-branch.json`, raw trace omitted) ? Rank 1 (`r1-branch.json`, raw trace omitted) ? Rank 2 (`r2-branch.json`, raw trace omitted) ? [Worker](peer.json)

Run `python -B branch_report.py --confidence` from the parent directory to check rank agreement, independent score recomputation, accepted prefixes, positions, action codes and the peer sequence. All 1,924 exchanges including warmups were checked. The standalone lab uses one active sequence, fixed-length greedy output and read-ahead for Engram. It does not change the managed service or handle stochastic tree verification.
