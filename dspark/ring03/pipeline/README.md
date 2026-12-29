# Live DSpark experiments on Ring 03

Four GB10 Sparks run the same DeepSeek V4.1 Flash 1214 target. The remote peer is rtx5090-host's RTX 5090, connected through rank 1's 1 GbE interface. All requests use greedy verification, a single client, no prefix reuse and fixed draft width. This is a disposable experiment. The managed service uses a different sampling policy.

## Seven candidates per round

On the 384-token list, wider verification improved **both** placements. The [seven-token runs](fixed7/results.json) and [five-token runs](fixed/results.json) produced identical token IDs across all 24 measured requests.

| Placement | Five candidates | Seven candidates | Change |
| --- | ---: | ---: | ---: |
| Local | 149.16 tok/s | 167.59 tok/s | +12.4% |
| Remote synchronous | 141.43 tok/s | 156.11 tok/s | +10.4% |

With seven candidates, the verifier accepted 1,338 of 1,477 offers in each placement, across four runs of 211 total verification rounds. The drop from 256 rounds at width five offset the greater cost of individual rounds. The remote path still trailed local drafting by 6.8% at width seven. The 1 GbE link carried a 16-byte header, 3,072 bytes per retained row and a 32-byte reply. Median rank 1 time from staging through receipt was 2.762 ms. This timer excludes the sharded projection and returning the IDs to the other ranks.

The [second configuration](ranks7.json) uses only the seven- and eight-row capture sizes for a single active request. The broad multi-batch tuning run was stopped without serving. Changing width also changed captured shapes, kernel choices and rank ID packing. Compare whole configurations across widths. Within each width the placement comparison uses one running target. The target checkpoint default is five candidates.

The [seven-candidate mixed workload](mixed7/results.json) gave 79.53 tok/s locally and 72.69 tok/s remotely. The [original five-token study](../summary.json) yielded 79.53 and 72.77 tok/s, respectively. Code, story, counting and log-summary prompts each ran twice per mode for 256 tokens. We saw 13 distinct output sequences over 16 seven-token trials. Only the list returned identical tokens across the four runs. The change in mixed performance is too small to distinguish from run-to-run variation. Keep five candidates as the default. Seven is useful on the highly predictable workload.

## Overlap and buffer tests

The [five-candidate sweep](fixed/results.json) repeats the same 384-token list four times per mode. All 16 outputs had identical token IDs. Each position in the run order contains each mode once. Combined decode rate divides all tokens after the first streamed batch by their total elapsed time. The [rank 1 timings](fixed/mesh.csv) cover staging and transfer through receipt of the draft. They exclude the preceding target projection and subsequent rank distribution.

| Mode | Decode tok/s | Range | Accepted / offered | Verifier rounds |
| --- | ---: | ---: | ---: | ---: |
| Spark-local | 149.16 | 146.10–151.21 | 1,279 / 1,280 | 256 |
| 5090 synchronous | 141.43 | 140.67–143.03 | 1,278 / 1,280 | 256 |
| 5090 with a reusable pinned buffer | 140.48 | 136.88–142.96 | 1,278 / 1,280 | 256 |
| 5090 with the buffer and lookahead | 116.71 | 113.86–119.78 | 1,227 / 1,585 | 317 |

The pinned-buffer path is called `fast` in the experiment. The measured range overlaps that of ordinary synchronous offload. We saw no reliable benefit. The ordinary path remains the remote control.

After returning five candidates, the RTX can replay an 11-position draft graph. It evaluates only the last six vocabulary outputs and conditions the Markov walk on the fifth proposal. The first new prediction guesses the verifier's bonus token. The remaining five predict the next round. This extends the model beyond its five-position checkpoint default. It cannot use the next round's actual target features until those arrive. The Spark consumes a forecast only after full acceptance, a matching bonus token and an exact position check. On a hit it sends fresh context and the last candidate, then immediately hands the forecast to the unchanged target verifier. A miss requests an ordinary fresh draft. The peer still needs the state update for a hit.

The [worker log](steps.json) records sequence, first position, count, foreground nanoseconds, operation and background nanoseconds. Operations 0 and 3 are ordinary and pinned-buffer requests. Operation 1 returns a normal draft before making a forecast. Operation 2 is a send-only update with the next forecast computed in the background. There were 84 hits in 321 post-prefill exchanges in the lookahead trials, including work scheduled beyond the last output. Median foreground send time on a hit was 0.035 ms versus a 2.607 ms round trip on a miss. The prior forecast read precedes this timer. Fewer successful predictions meant 61 extra verifier rounds. Lookahead remains opt-in. The two-success gate (`adaptive`) received only a smoke test.

## Test boundaries

The verifier uses the installed SparkRing image, NVFP4 draft and Markov heads locally, and b12x through the pinned Hyperflare recipe with BF16 heads remotely. The compressed expert weights and target-side projections stay in their model-native formats. The wire carries projected BF16 feedback without further quantization. The peer is loaded in both modes, and the local drafter is resident even when bypassed. No memory or concurrent serving benefit is claimed.

The [five-token configuration](ranks.json) records the temporary replicas, memory snapshots and exact plugin hashes. The first sweep used the original three BF16 channels per token for distribution inside the ring. The later implementation uses two channels. It centers the upper bits of each vocabulary ID in the exact BF16 integer range. This keeps a seven-token reply within the same 16-element rank distribution buffer. The unit tests cover every ID and reject invalid values.

The controller changes modes between completed requests only. Model traces, rank snapshots and trial JSON files are local research records. No endpoint is meant for deployment or untrusted clients.


## Reproduce and audit

Use the existing [lab prerequisites and staging](../README.md). From the ring03 directory, run `python -B -m unittest test_pipeline`, `python -B audit.py` and `python -B compare.py` for offline checks. The comparison joins both [five-slot](steps.json) and [seven-slot](steps7.json) worker traces with the corresponding rank 1 CSV files. Hardware IDs and per-worker RSS and swap snapshots are in the two ranks files. The RTX worker reported 2,127,904 KiB host RSS and zero swap in the seven-slot run.

To repeat the seven-token measurement on this idle lab, use `python -B cluster.py create --seven` and `python -B cluster.py start`. Run `python -Bu peer.py --seven` in a second terminal. Wait for READY and a successful health check on rank 0's loopback port 18015. Run `python -Bu sweep.py seven NEW/fixed7` then `python -Bu sweep.py seven-mixed NEW/mixed7` with a fresh directory. Run `python -B cluster.py local`, `python -B cluster.py stop` and `python -B cluster.py remove` when finished. Retrieve pipeline-7-steps.json from the peer staging directory. Run `python -B analyze_pipeline.py NEW/fixed7` and the same command for NEW/mixed7. A new sweep must use a fresh output directory. For the five-token overlap experiment, omit --seven on both hosts and use the smoke and fixed sweeps. The current two-channel encoding applies to both widths on future runs.

The additional placement names are experimental. The server and verifier must start with matching widths. The seven-token path performs synchronous offload. Neither wider graphs nor lookahead are enabled on the managed ring. The first broader seven-token configuration never served a request. Repeated short and mixed prompts measure single-request greedy decoding, without prefix reuse or asynchronous multi-request queuing.
