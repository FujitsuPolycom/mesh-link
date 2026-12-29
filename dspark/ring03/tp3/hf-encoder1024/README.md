# Skipping intermediate decoder work before remote drafting

At the same prefill width, skipping eligible decoder passes preserved the target state and the entire remote proposal trace. Across eligible prompts the 512-row run improved from **1,212 to 1,495 prompt tok/s** (+23.3%). The 1,024-row run improved from **1,543 to 1,752** (+13.6%). These pooled rates divide total prompt tokens by total prefill seconds across the four eligible prompts and two orders at each width. The two widths used different prompt sets.

| Chunk rows | Prompt | Encoder-only calls | All chunks with decoder, tok/s | Guarded prefill, tok/s |
|---:|---:|---:|---:|---:|
| 512 | 769 | 1 | 1,051 | 1,241 |
| 512 | 1,025 | 1 | 1,133 | 1,299 |
| 512 | 1,536 | 2 | 1,312 | 1,642 |
| 512 | 1,903 | 3 | 1,260 | 1,645 |
| 1,024 | 1,281 | 1 | 1,349 | 1,530 |
| 1,024 | 1,536 | 1 | 1,399 | 1,662 |
| 1,024 | 1,792 | 1 | 1,663 | 1,842 |
| 1,024 | 1,903 | 1 | 1,736 | 1,936 |

On the 1,903-token input with 1,024-row chunks, time to first token fell from 1.073 and 1.079 s to 0.958 and 0.968 s. The ordinary target-only control took 1.070 s. In the ordinary remote path the first token was ready after 1.076 s on average and the 5090 exchange and remaining setup took another 0.020 s. Prompt ingestion precedes the remote call. Differences between this lab and the prior 4-Spark baseline 128K TP4 service cannot be assigned to TP width or remote drafting alone.

## Rule and tests

The `qualify/deepseek41_remote.py` uses the recipe's encoder-only graph when more than 256 live tokens will remain after a complete chunk. It keeps encoder KV, indexing and Engram updates. The final decoder replay is responsible for recomputing the suffix and constructing the drafter's 128-row context. The `helios/src/scheduler.rs` derives its protection window from the largest unsplit prefill shape. The standard catalog leaves 256 unsplit. This lab has one uninterrupted prompt, no logprobs, no checkpoint cuts and no restored prefix. A general native policy also needs to honor all intervening stops and cache boundaries.

Each shape had nine inputs. Five were ineligible controls, including 1, 128 and 256 remaining tokens, a 97-token warmup and a 17-token reset. Each had one target-only run and four remote runs, with the ordering of full and guarded execution reversed. All 72 offloaded completions matched their same-width target controls, totaling 1,440 remote output IDs. For every eligible input a separate pre-sampling pass on each rank compared final logits, unprojected and projected feedback, the request state row and live pages as bytes. No differences occurred in 34,254,592 bytes per rank for the 512-row runs or 35,279,872 for 1,024. The [worker records for 512](../hf-encoder512/peer.json) and [1,024](peer.json) matched all 176 and 160 exchanges respectively.

This is a diagnostic at temperature 1.0 with the native recipe decoder, a Python coordinator and an RTX 5090 on 1 GbE. All ranks exited zero and reported no process swap. Peak sampled RSS was 3,155,580 / 3,147,972 / 3,154,216 KiB for 512 and 3,289,968 / 3,278,080 / 3,284,092 KiB for 1,024. Worker RSS sampled during the 512-row run was 2,391,800 KiB with zero swap. The 1,024-row run lacks a worker memory sample. The 1,903-token input repeats the same structured records. Changing the width itself can change output, as the [chunk comparison](../hf-1024/README.md) shows.

From the TP3 directory run `python -B hf_encoder_report.py hf-encoder512` and `python -B hf_encoder_report.py hf-encoder1024`. To repeat on the staged lab, start a fresh `python -Bu hf_lab.py worker` for each run, wait for READY and use `python -B hf_lab.py recipeenc512` or `python -B hf_lab.py recipeenc1024`. Wait for three zero exits and worker close, then `python -B hf_lab.py collect NEW` and `python -B hf_encoder_report.py NEW`.

[512-row results](../hf-encoder512/summary.json) · [1,024-row results](summary.json) · [512-row sources](../hf-encoder512/sources.json) · [1,024-row sources](sources.json)
