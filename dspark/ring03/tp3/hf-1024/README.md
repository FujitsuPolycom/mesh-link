# Larger prefill chunks for remote DSpark

**The 1,903-token case took two prefill passes instead of 15.** On three GB10s, first-token time fell from 3.39 and 3.81 s to 1.08 s in both 1,024-row runs. The same 48 output tokens were generated at both sizes. The 5090 received the last 128 prompt positions in a single exchange.

**The 128-row default stays in place.** The 417-token dispatch and 740-token maintenance prompts and the 17-token reset produced different continuations across sizes. Changing prefill width can alter model execution even with identical sampling seeds. Each of the 48 offloaded requests across the two trials matched the target-only control at its own capacity, and the repeated runs reproduced the same token decisions. These checks cover 1,792 offloaded output IDs in total.

## Prompt throughput

Rates are prompt tokens per second, pooled over two offloaded runs per cell. Each trial loaded a 128-row graph and one larger graph simultaneously. Compare within each pair of columns. The two trials have separate launches and the 1,024-row trial reserves larger RoCE buffers. The boundary input is a different length in each trial to leave a final chunk with one live token.

| Prompt tokens | 128 control | 512 rows | 128 control | 1,024 rows |
|---|---:|---:|---:|---:|
| 99, warmup | 358 | 313 | 347 | 262 |
| 513 or 1,025, one-row tail | 513 | 961 | 534 | 1,327 |
| 417, ferry dispatch | 485 | 1,078 | 482 | 898 |
| 740, turbine report | 550 | 1,057 | 544 | 1,420 |
| 1,903, repeated turbine input | 551 | 1,243 | 525 | 1,727 |
| 17, reset | 113 | 84 | 109 | 66 |

The 1,903-token 1,024-row runs took 1.102 s each including the draft handoff. The paired controls took 3.412 and 3.832 s. The 740-token 1,024-row runs took 0.521 and 0.522 s versus 1.368 and 1.354 s. Throughput includes graph execution, staging, request setup and remote initialization. First-token time ends when the first target token is ready, before remote initialization. Timers exclude checkpoint loading, compilation and tokenization. The short prompt is a deliberate reset probe after the largest input.

## Why results can differ

The `hyperflare_recipes/recipes/deepseek41/decoder_prefill.py` computes global KV from all encoder rows. A larger prefill graph runs its decoder on the final 128 live positions of each chunk. For a truncated chunk the recipe establishes a fresh sliding-window boundary. Graph geometry also changes the numerical path. The 17-token case differed despite fitting in a single window, so suffix truncation alone cannot explain the divergence. In each trial, the target-only comparisons first differed at output index 0 on dispatch and 15 on maintenance. The reset first differed at index 2 with 512 rows and 0 with 1,024. The warmup, one-row tail and 1,903-token cases matched across sizes over their measured output budgets. No trial measures output quality or the native TP4 service.

The `qualify/deepseek41_remote.py` translates each retained row back to an absolute prompt position before the next replay reuses the scratch. A one-token tail carries forward the previous chunk's final 127 live positions. The [history checks](../hf_history.py) cover three half-rate encoder index sources and five full-rate sources on the retained suffix. Both controls and offload use deterministic MoE output and identical tie handling. The same 1 GbE worker, checkpoint, seeded temperature-1.0 sampler and trim policy are held fixed within a pair. Each size gets a target-only run, then the two offload orders are reversed. There were 278 checked exchanges per trial.

The 512-row rank RSS peaks were 3,388,508 / 3,377,172 / 3,392,460 KiB and the 5090 worker sampled 2,392,004 KiB. The 1,024-row rank RSS peaks were 3,496,584 / 3,487,760 / 3,495,304 KiB and the worker sampled 2,392,108 KiB. The lowest sampled device memory remaining on a Spark was 1,458,941,952 and 1,655,881,728 bytes respectively. All processes reported zero swap and exited zero.

## Try it

From the workspace on workstation, with the [lab hosts staged](../hf-recipe/README.md), run this command to compare an offloaded completion with a target-only completion at the same width.

```powershell
$lab = 'mesh-link/dspark/ring03/tp3'
python -B "$lab/hf_prompt.py" --file "$lab/hf-wide/examples/turbines.txt" --prefill-rows 1024 --tokens 1024 --seed 7138
```

Omit `--prefill-rows` for 128 or use `--prefill-rows 512` to try the intermediate size. Each request still allows 2,031 total positions for input and output. The 256-row case has CPU window tests only. The local [Recipes patch](recipe-qualification.patch) reproduces the staged tree against revision `1c4b9e62b105b7f25b3274f0e0aaf6730211e175`. Transport, tie-breaking hooks and lab options stay outside the patch. No native serving operation or installed core changed.

The [separate command-line run](../hf-1024-long/summary.json) took 0.503 s to first token and 0.550 s through remote draft initialization on the 740-token file (1,345 prompt tok/s). Decode took 20.88 s for the remaining 1,023 tokens, or 49.00 tok/s. All 1,024 IDs matched the same-capacity target-only control and the first 64 matched the preceding 1,024-row trial. The 5090 supplied 716 accepted draft tokens across 307 rounds. No EOS occurred. Decode quarters reached 41.15, 45.07, 57.84 and 56.07 tok/s. This completion differed from the 128-row run, so their decode speeds are not a matched comparison. Closing rank RSS was 3,271,276 / 3,256,864 / 3,273,316 KiB and sampled worker RSS was 2,263,820 KiB. All reported zero swap and exited successfully.

Run `python -B hf_chunks.py hf-512` and `python -B hf_chunks.py hf-1024` from the TP3 directory to audit saved traces. For live tests start `python -Bu hf_lab.py worker`, wait for READY, run `python -B hf_lab.py recipe512` or `python -B hf_lab.py recipe1024`, wait for three zero exits in `python -B hf_lab.py status` and worker close, then run `python -B hf_lab.py collect NEW` and `python -B hf_chunks.py NEW`. Each trial uses a fresh worker.

[512-row results](../hf-512/summary.json) · [512-row sources](../hf-512/sources.json) · [1,024-row results](summary.json) · [1,024-row sources](sources.json) · Target traces (`r0-branch.json`, raw trace omitted) · [Worker journal](peer.json)
