# The inference lab in one page

December 19, 2026. One 5090 can supply speculative drafts to three Sparks over 1 GbE. The strongest evidence so far is for memory savings and correct sharing. Local drafting still wins the matched four-Spark speed tests.

| What we built | What we measured |
| --- | --- |
| [Two-5090 pipeline](decoder/MISTRAL.md) | A 43.9 GiB BF16 Mistral 24B split across two 32 GB GPUs. One 10 KiB activation per position crosses Ethernet. Long prompts remained slow. |
| [Qwen4 boundary reconstruction](qwen4/README.md) and [CUDA replay](qwen4/full/speed/README.md) | Recomputing layer inputs from the BF16 residual cut the 512-row exchange from 149 to 75 ms. The split 35B runner reached 40.8 tok/s, versus about 51 on one card in that runner. |
| [Native Qwen4 service](native-flare/README.md) | A separate optimized single-5090 deployment with speculation reached median 329 tok/s on code and 252 on prose. These are different runtimes and workloads. |
| [Remote DeepSeek 1214 drafter](dspark/ring03/routes/README.md) | Same 384 list tokens on TP4 at 165.6 tok/s locally, 157.1 over 1 GbE and 157.3 over direct 10 GbE. The faster cable shaved 0.245 ms off a full exchange. |
| [Three-Spark Hyperflare verifier](dspark/ring03/tp3/README.md) | All 40 target layers ran on three GB10s with seven candidates from the 5090. Removing local draft weights saved 2.59 GiB per Spark in the loader comparison. All 224 diagnostic IDs matched target-only execution. |
| [Overnight stability](dspark/ring03/tp3/night-20261218/README.md) | 10,246 requests, 648,976 output tokens, 857 exact target-only checks and 1,485,960 matching replayed proposal IDs. Two and four interleaved sessions averaged 38.4 and 36.9 aggregate tok/s including prompt processing. One verifier ring, shared model and serialized draft execution. |
| [Adaptive verification](dspark/ring03/tp3/depth-test/README.md) | Three or seven candidates averaged 56.0 versus 51.2 tok/s for fixed seven on repeated prompts. Some continuations changed, so this stays experimental. |
| [Engram read-ahead](dspark/ring03/tp3/read-test/README.md) | Median first-pass staging fell from 51.2 to 2.0 ms per decode step. Fixed-width output IDs matched. The advantage disappeared on warm reads. |

## Three-path drafting

The [live TP3 trial](dspark/ring03/tp3/branch-test/README.md) produced identical IDs for each prompt across all 36 measured runs. Using three branches raised story decode from 25.1 to 27.7 tok/s. It hurt predictable work, so always branching fell from 46.2 to 34.1 tok/s across the mixed test. The history-based switch reached 45.8. The linear path remains the default.

## Confidence selects when to branch

The 5090 now scores each continuation before the Sparks choose a shape. At a fixed eight-row target budget this raised pooled decode by **9.6%** on the [four original prompts](dspark/ring03/tp3/confidence-test/README.md) and **11.8%** on [eight new prompts](dspark/ring03/tp3/heldout-test/README.md). All 32 paired confidence outputs matched linear drafting exactly. Stories benefited most. Predictable sequences and code were slightly slower. Adding a smaller graph changed outputs, so that variant remains separate.

## Moving the remaining decisions onto the Spark fabric

With the 5090 still on 1 GbE, [RoCE for two per-step decisions](dspark/ring03/tp3/link-test/README.md) raised confidence-based decode from **42.11 to 53.88 tok/s (+28.0%)** in the diagnostic. Linear drafting with CPU coordination reached 38.06 tok/s in the same four-arm experiment. The combined change was **+41.5%** with identical output IDs on all eight prompts in both orders. The [single-anchor experiment](dspark/ring03/tp3/shared-test/README.md) also matched the controls but reduced speed by 3.6% relative to repeated-anchor confidence drafting.

## Sampled decoding with a remote drafter

On the [paired temperature trial](dspark/ring03/tp3/tail-test/README.md), shared Gumbel draws raised temperature-1.0 decode from 39.80 to 44.81 tok/s. Trimming weak tails reached **47.34 tok/s (+19.0% combined)**. Reinvesting rows at the first token reached 45.41. The same trim rule took greedy decode from 52.52 to 54.25. All 28 comparisons against target-only output matched. Rates exclude prompt processing and random-table setup.

## Longer responses and verifier repeatability

The [384-token study](dspark/ring03/tp3/long-test/README.md) compared a later fork against trimming alone. On six matched temperature-1.0 requests, trimming reached 46.55 tok/s and later branching reached 46.51. The latter saved 14 rounds but each round cost more. Both exchanged about 1.16 Mb/s of application data with the 5090. Two longer dispatch cases and a separate 1,024-token completion failed exact output parity.

[Replaying the same cache and inputs without a drafter](dspark/ring03/tp3/stable-test/README.md) reproduced logit differences once the target had to select among more than 512 history positions. A diagnostic tie-break by logical position preserved selected scores and made all 90 fixed-state replay comparisons repeatable on every rank. [The sampled recheck](dspark/ring03/tp3/canonical-test/README.md) uses this reference on the previously failing cases.

All eight paired outputs in that recheck matched target-only generation. At temperature 1.0, the 740-token maintenance prompt produced 1,024 tokens at 62.10 tok/s with trimming and 63.73 with later branching. The two 384-token dispatch completions averaged 48.56 and 48.25 respectively. The mixed results favor retaining trimming as the baseline and leaving the new branch rule experimental.

## Faster deterministic history selection

The [cutoff implementation](dspark/ring03/tp3/fast-proof/README.md) matched the full sorting reference on all 221 replay blocks. It saved 2.18 ms on average per captured verifier forward on rank 0. In the [matched live run](dspark/ring03/tp3/fast-live/README.md), decode rose from 56.46 to 58.24 tok/s across six pairs. Five improved and one slowed by 3.9%. All 12 speculative outputs matched target-only generation. The 1,024-token maintenance response reached 66.04 tok/s with trimming and 66.50 with later branching. These results compare two diagnostic implementations with the same tie rule.

## Hyperflare recipe prefill and remote draft handoff

The [recipe qualification](dspark/ring03/tp3/hf-recipe/README.md) uses Hyperflare's DeepSeek prefill decoder, then sends the final 128 committed positions or the whole shorter prompt to the 5090 in one transaction. All 224 sampled output IDs matched both controls. The remote path accepted 125 draft tokens across 94 verification rounds. This checks the recipe boundary in an isolated driver. The native Helios speculative graph currently combines drafting and verification.

The [extended recipe test](dspark/ring03/tp3/hf-wide/README.md) applied deterministic history selection during both prefill and decoding. All 1,600 sampled tokens matched the target-only outputs. A 740-token input produced 1,024 tokens at 56.43 decode tok/s. The 1,903-token boundary case sent just 128 prompt rows and reached its first token in 3.42 s. The lab command accepts multiple independent UTF-8 files per load, up to 2,031 total tokens per request.

## Larger prefill graphs

In the [paired prefill trials](dspark/ring03/tp3/hf-1024/README.md), a repeated 1,903-token input reached 1,727 prompt tok/s with 1,024 rows versus 525 with 128. Time to first token fell from 3.39–3.81 s to 1.08 s, and all 48 output tokens matched across sizes. All 48 remote runs matched their same-size targets. Three of six prompts in each trial changed continuations across sizes. The 128-row default remains in place. The private lab command also accepts `--prefill-rows 512` and `--prefill-rows 1024`.

## Encoder-only prefill and offloaded draft latency

The [encoder-only comparison](dspark/ring03/tp3/hf-encoder1024/README.md) preserved logits, KV pages, continuation state and draft feedback byte for byte on eligible requests. Pooled prompt throughput rose 23.3% with 512-row chunks and 13.6% with 1,024-row chunks on different eligible input sets. On the 1,903-token input the 1,024-row path averaged 1,936 prompt tok/s. The lab does not use the full TP3 row-sharded native prefill setup.

The [offloaded draft comparison](dspark/ring03/tp3/hf-draft-tuned/README.md) isolated the cost of GPU sampling-buffer refills. With the 5090 tuned, GPU read-ahead cut p95 worker time from 8.91 to 2.97 ms and raised pooled decode from 53.62 to 54.94 tok/s. Selectively verifying a four-candidate path and a two-candidate sibling reached 55.22 tok/s. All 36 remote outputs over the tuned and untuned study matched corresponding target-only controls. These are the same three prompts in two orders per worker setup.

The [combined command](dspark/ring03/tp3/hf-combined/README.md) produced two 512-token responses that matched their target-only controls. The harbor example retrieved a unique repair label from the first chunk while sending only the final 128 prompt positions to the 5090.

## Boundaries

The TP3 experiments use a standalone Python harness with Hyperflare model components, CUDA graphs, RoCE and the real checkpoint. These fixed-length diagnostics use greedy decoding except for the explicitly sampled trials. The TP4 serving tests use a separate vLLM lab. Compare rates within a study. A quantized two-Spark verifier, Jetson clients, multiple independent verifier groups and multiple distinct drafter models sharing a 5090 remain unproven.
