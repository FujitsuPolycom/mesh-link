# TP3 Hyperflare verifier with an RTX 5090 drafter

See the [Python text API](hf-api/README.md) for the standalone OpenAI-compatible diagnostic endpoint, and the fixed-budget trials below for the individual measurements.

The isolated diagnostic runs DeepSeek V4.1 Flash 1214 across three physical GB10s and sends projected feedback to rtx5090-host's RTX 5090 over 1 GbE. All 40 target layers execute through the Hyperflare recipe. The Sparks retain the feedback projections and omit the three draft layers. The 5090 loads those draft layers and the shared embedding and vocabulary head. Each reply contains seven proposed IDs.

See the [Engram read-ahead tests](read-test/README.md) and [adaptive verification comparison](depth-test/README.md) for subsequent timing and correctness experiments.

See the [three-path trial](branch-test/README.md) for the packed verifier and live branch measurements.

The [confidence comparison](confidence-test/README.md) and [eight-prompt follow-up](heldout-test/README.md) measure when to switch between an eight-row line and a three-path fork.

The [GPU decision exchange](link-test/README.md) moves two control operations onto RoCE. The [shared-anchor trial](shared-test/README.md) reclaimed two verifier rows but cost more per fork.

The [temperature and TailSkip trial](tail-test/README.md) uses a shared seed for independent target and draft logit calculations. At temperature 1.0, pooled decode reached 47.34 tok/s with trimming versus 39.80 with greedy proposals. The greedy target reached 54.25 tok/s with trimming. The new two-path fallback underperformed trimming at both temperatures.

The [longer trial](long-test/README.md) adds two new fork depths, a bounded random buffer, separate first-token timing, and a 2,048-position lab allocation. All three sampled workloads that stayed below 512 positions matched on two seeds each. On that subset, the later alternative saved 14 rounds and tied trimming for speed. The longer sequences exposed a target repeatability issue. See the [fixed-state isolation](stable-test/README.md) for the score-preserving diagnostic tie-break and the [full-length recheck](canonical-test/README.md) for results with the 5090 reconnected.

## Results

The [early-layer readout](hf-lens/README.md) measures how often a 5090 on 1 GbE predicts the target's acceptance decision before the TP3 verification graph finishes.

The [asynchronous drafting and width comparison](hf-horizon/README.md) tests precomputed DSpark backbones and 8-, 12- and 16-row verification. Fresh, seven-token proposals with eight-row verification led the matched workload at 54.60 tok/s. The [independent target replays](hf-shape/summary.json) separate changes caused by target width from acceptance errors. The [second-guess trial](hf-early/README.md) saved 14 verification rounds across four prompts with no repeatable speed gain.

The [combined diagnostic](hf-combined/README.md) runs the tuned remote worker with GPU read-ahead and optional two-path drafting and encoder-only prefill. See the [draft comparison](hf-draft-tuned/README.md) and [prefill comparison](hf-encoder1024/README.md) for the isolated measurements.

The [Hyperflare recipe prefill study](hf-1024/README.md) compares 128 rows with explicit 512- and 1,024-row prefill graphs while keeping the offloaded DSpark feedback window at 128 positions.

The [cutoff selection test](fast-proof/README.md) compared a faster tie-break with the dense reference on 221 fixed-input blocks. The [paired live test](fast-live/README.md) reached 58.24 versus 56.46 tok/s across six temperature-1.0 pairs. Both methods used 917 rounds and matched every target-only output. The cutoff implementation remains an opt-in lab path.

The [CUDA graph replay check](replayed/summary.json) used three prompts and a repeat of the first prompt. **All 224 output IDs matched** the same verifier taking one target token per step, across all three ranks. The 78 recorded frames include prompt processing. The fixed output lengths deliberately continue through end-of-sequence tokens, so decoded text may contain delimiters and extra text after an answer.

| Prompt | Input | Output | Verification rounds | Accepted candidates |
| --- | ---: | ---: | ---: | ---: |
| Powers of two | 22 | 32 | 8 | 24 |
| Number list | 33 | 144 | 20 | 125 |
| Station name lookup | 185 | 16 | 7 | 11 |
| Powers of two after the other requests | 22 | 32 | 8 | 24 |

The lookup recovered Magnolia. The number list and lookup each passed the 128-position sliding window boundary. Counts include the whole final verification step even when its accepted prefix extends past the requested output limit. The control uses the same eight-row verifier with only one live decode row, so its timings cannot establish a speed advantage over optimized local speculation. This is a functional diagnostic, outside Helios scheduling and signed-core serving.

In the [two-connection check](interleaved/summary.json), the same ring alternated the list and lookup streams at each feedback boundary. Each used a separate target state row, page range, draft state row and connection sequence. The RTX shared its weights and serialized execution. Both outputs matched their single-stream target-only controls. We then replayed each stream's original GPU feedback separately. All 25 list frames and 31 lookup frames returned identical seven-ID replies (392 candidate IDs in total, including prefill). Worker time from receiving the payload to sending a reply had medians of 2.16 and 2.20 ms. This checks isolation at the measured load. Neither Jetson clients nor concurrent independent verifiers were tested.

The [initial negative case](first/r0-actual.json) used reserved state row zero. Both paths repeated the same wrong number. The corrected run uses rows starting at one, verifies a nonempty attention window and checks the last three committed Engram tokens on every step. The [corrected eager run](corrected/r0-actual.json) and the replayed powers prompt both return the sequence through 512.

## Implementation

* The [target loader](target.py) uses the original checkpoint on each Spark. It reads the selected raw FP8 Engram rows and scales synchronously from local NVMe using the recipe's hashes. It retains one global projection per rank and no local draft backbone.
* The installed native extension did not expose the proxy expected by this revision. The isolated process uses the pinned b12x RoCEnante provider on an open two-link chain, with Gloo as the control group. Each rank first checks a BF16 all-reduce with known inputs. [Verification](forward.py) uses the recipe's existing eight-row forward and accepted-state commit. [Replay](replay.py) captures that forward only. Python handles table reads, proposal exchange, global greedy selection, commit counts and scheduling. The vocabulary maximum excludes the 128 padded columns on rank 2.
* [Generation](generate.py) commits the longest matching candidate prefix and the target's correction or bonus. The next step uses that last token as its anchor. The [peer](../server.py) preserves BF16 feedback and uses the recipe's KV commit and Markov head. The paired path accepts exactly two connections from the same lab sender. It is not a general network service.
* Source revisions and checkpoint details are in the [TP3 load report](../routes/README.md). The three ranks use spark-0, spark-1 and spark-2. The verifier runs with fixed prompts, no sampling, no continuous batching, and no public endpoint. The four replay cases share one live connection. The paired trial starts fresh. All processes exited after testing.

## Recheck

From this directory run `python -B audit.py corrected`, `python -B validate.py replayed` and `python -B validate_pair.py` for the saved evidence. The same eager audit must reject `first`.

For this lab only, use the existing private NVMe staging directories recorded by the TP3 loader. Run `python -Bu ../peer.py --seven` on workstation and wait for READY. In another shell run `python -B run.py replay` and check `python -B run.py status` until each rank exits with code zero. Collect into a fresh directory with `python -B collect.py NEW --suite`, then run `python -B validate.py NEW`. For the paired test start a fresh worker with `--seven --pair`, run `python -B run.py pair` and collect with `python -B collect.py NEWPAIR --pair`. Only one group may run at a time. Collection reads the most recent worker trace, so collect before reusing the worker directory.
