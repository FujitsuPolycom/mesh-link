# Faster TP3 token decisions over RoCE

**53.88 tok/s with confidence and RoCE, up 27.95% from 42.11 with confidence and Gloo.** Linear drafting rose from 38.06 to 48.07 tok/s. The combined change over linear with Gloo was 41.54%. The 5090 link stayed on 1 GbE throughout.

The three Sparks already used RoCE for model operations. Two small, frequent decisions were still coordinated by the diagnostic harness through Gloo. The [new channel](../link_lab.py) uses one prepared b12x FP32 all-gather twice. First the three ranks exchange local maxima and integer-exact vocabulary IDs. Then the ranks take rank 0's returned proposals and scores from a second gather. Only 24 FP32 words per rank are needed per operation. The host still coordinates steps, consumes results and communicates with the RTX. This is a comparison within the standalone Hyperflare diagnostic, not a performance claim about the native Helios server.

## Decode rate

Each cell pools two warmed 64-token requests on the same target. The final column isolates the change from Gloo to RoCE under the confidence policy. Pooled throughput is total output tokens after the first divided by total decode time. Slower requests have greater weight. The benchmark rotates each arm through the four positions, then reverses the order per prompt. No measured case used the slower [shared-anchor layout](../shared-test/README.md).

| Prompt | Linear Gloo | Confidence Gloo | Linear RoCE | Confidence RoCE | Transport gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Island story | 20.86 | 26.21 | 27.18 | 33.94 | +29.5% |
| Warehouse story | 23.14 | 30.45 | 29.07 | 38.62 | +26.8% |
| Merge intervals | 72.27 | 69.35 | 89.40 | 89.38 | +28.9% |
| Circular queue | 87.14 | 85.62 | 106.56 | 106.41 | +24.3% |
| Sensor summary | 38.83 | 41.35 | 47.86 | 52.79 | +27.7% |
| Meeting notes | 23.94 | 23.69 | 30.29 | 30.51 | +28.8% |
| Square table | 73.67 | 71.94 | 90.30 | 91.00 | +26.5% |
| Alphabet | 79.33 | 79.32 | 103.36 | 101.68 | +28.2% |
| Pooled | 38.06 | 42.11 | 48.07 | 53.88 | +28.0% |

The confidence policy with RoCE reached 54.01 and 53.74 tok/s on the two passes. The same policy with Gloo reached 43.32 and 40.96. Both linear and confidence RoCE beat their same-policy Gloo counterpart on every matched request. Across all four arms each prompt produced the same output IDs. Within each policy, both transports also had identical proposal histories, decisions and committed prefixes. Confidence verified 306 rounds, compared with 332 for linear. It chose three paths on 144 rounds and accepted an alternate on 42. The median confidence step fell from 77.74 to 60.77 ms. The vote timer includes outstanding verifier work, so its change cannot be attributed entirely to message latency.

## Scope and evidence

One active sequence, real DeepSeek V4.1 Flash 1214, three GB10s in an open chain, one RTX 5090, seven greedy candidates, eight verifier rows, Engram read-ahead. There were 64 measured requests and four warmups. This sample covers eight prompts and short outputs. All ranks exited zero and reported zero process swap. No managed service was changed.

[Results](report.json) ? Rank 0 (`r0-branch.json`, raw trace omitted) ? Rank 1 (`r1-branch.json`, raw trace omitted) ? Rank 2 (`r2-branch.json`, raw trace omitted) ? [1,664 worker exchanges](peer.json)

From the parent directory run `python -B link_report.py` for the offline audit. It checks worker sequence numbers, rank agreement, accepted paths, request order and matched tokens. To reproduce on the staged lab, run `python -Bu ../peer.py --seven --tree`, wait for READY, then `python -B run.py link` in a separate shell. Check `python -B run.py status` for three zero exits. Use `python -B collect.py NEW --branch` and call `link_report.audit("NEW")`. The startup check compares the RoCE packet contents against Gloo for several sizes before timing begins.
