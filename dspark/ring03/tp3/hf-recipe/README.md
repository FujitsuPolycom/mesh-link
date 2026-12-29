# DeepSeek V4.1 remote drafting after Hyperflare prefill

The five temperature-1.0 prompts matched all 224 target-only output IDs, both within the same process and across an independent target launch. The remote path committed 125 draft tokens inside the output budgets and used 94 verification rounds. All 99 worker exchanges agreed with the three rank traces. Five exchanges initialized a prompt and the others followed a committed decode block.

| Input tokens | Target prefill chunks | Feedback start | Rows sent | Output tokens | Verification rounds | Accepted drafts in budget |
|---:|---:|---:|---:|---:|---:|---:|
| 99 | 1 | 0 | 99 | 48 | 24 | 23 |
| 128 | 1 | 0 | 128 | 32 | 5 | 26 |
| 129 | 2 | 1 | 128 | 48 | 19 | 28 |
| 417 | 4 | 289 | 128 | 64 | 28 | 35 |
| 17 | 1 | 0 | 17 | 32 | 18 | 13 |

The 417-token request completed target prefill and remote initialization in 0.841 s (496 prompt tok/s). The target had its first token after 0.820 s. These are single-run diagnostic timings, with the worker on default kernel plans. The comparison to the prior 4-Spark native TP4 baseline run is out of scope. That run measured a mean 13,961.7 uncached prompt tok/s at 128K in a signed-core server with a different graph catalog, hardware layout and prompt size.

The three target processes reported peaks of 3,112,904 / 3,114,156 / 3,119,552 KiB sampled RSS and zero swap. The worker sampled 2,263,928 KiB RSS and zero swap. All four exited successfully. See the [failed consistency check](../hf-first/README.md), [independent controls](../hf-controls/r0-branch.json), paired evidence (`r0-branch.json`, raw trace omitted), [worker frames](peer.json) and [summary](summary.json). The final diagnostic uses deterministic dynamic MoE output on both sides. The earlier launch lacked that setting on the Sparks.

## Try a raw prompt

On workstation in the Hyperflare workspace, with the pinned NVMe directories still staged and the three Spark GPUs free, run this PowerShell command.

```powershell
python -B mesh-link/dspark/ring03/tp3/hf_prompt.py "Explain how speculative decoding works in two clear sentences. The basic idea is" --tokens 80 --seed 2026
```

The command starts a single-use 5090 worker and three temporary Spark ranks and checks the output against an independent target-only generation in the same model process. Loading can take a few minutes. It runs a fixed output budget at temperature 1.0 and displays text only through the first EOS. The [long-request path](../hf-wide/README.md) adds deterministic history selection above 496 combined tokens and admits up to 2,031. This is a private lab protocol. The input, IDs and traces are written to lab scratch on the hosts. Use only non-sensitive prompts on the trusted lab LAN.

## Scope

This local qualification path runs the checkpoint's 40 target layers on three GB10 Sparks, with DSpark's three draft layers on the RTX 5090 in rtx5090-host. The target ranks import Ignition, the DeepSeek recipe and FlashInfer from versioned source archives. The `qualify/deepseek41_remote.py` in the Recipes checkout prepares the recipe's own `PreparedDecoder` in prefill mode with one sample per 128-position chunk. It reuses that decoder's committed continuation state during verification. It only sends the last 128 live feedback rows, even when those rows span two chunks. The code copies each retained slice before the next graph replay can overwrite it.

Each startup frame carries absolute position, count, the pending target token, seed and 1,536 BF16 values per retained position. Action 7 initializes the drafter's ring at the true positions. A nonzero starting position requires a full window. A 128-position suffix is 393,216 payload bytes, independent of earlier prompt length. At 1 Gb/s that payload alone takes 3.15 ms on an ideal link. Subsequent frames carry only the committed rows. The remote model makes no proposals during intermediate prefill chunks.

The caller is the [Python lab driver](../hf_trial.py). It uses captured decoder forwards, b12x RoCE coordination and local NVMe Engram staging. Shared Gumbel draws implement temperature 1.0 on a single raw completion. The target commits only verified prefixes. This check covers neither a signed core nor the Helios scheduler, prefix-cache restore, cancellation, batching, constrained generation or native FlashInfer chain sampling. The isolated 128-row shape and host staging cannot establish native TP4 performance.

## Native integration boundary

The `hyperflare_recipes/recipes/deepseek41/bootstrap.py` constructs the proposal and verification pieces separately and then combines them. [Helios](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/mtp-design.md) accepts a complete speculative graph and rejects standalone proposal and verification graphs. Its native stochastic verifier expects the exact draft distribution and separate random streams. The diagnostic's candidate IDs and confidence scores cannot substitute for that distribution.

An opt-in native design needs an approved boundary for remote proposals and accepted feedback. Keep the existing full-size prefill graphs and native verifier. Treat the remote draft window as request state with generation checks, cancellation, bounded timeouts and safe retirement. Test restoration, short and long prompt hits, interleaved requests and worker loss. Measure local and remote speculation on the same signed model and hardware with matched uncached work before attributing any prefill or serving gain. This design has no implementation in Helios.

## Reproduce

From the TP3 lab directory run `python -B checkout_lab.py stage` and `python -B checkout_lab.py check`. Start a target-only control with `python -B hf_lab.py recipecheck`. After three zero exits use `python -B hf_lab.py controls NEW/hf-controls`. Start the worker with `python -Bu hf_lab.py worker` and wait for READY. In a second shell run `python -B hf_lab.py recipe`. Wait for the worker to finish and check all three exits with `python -B hf_lab.py status`. Run `python -B hf_lab.py collect NEW/hf-recipe` and `python -B hf_report.py NEW/hf-recipe`. These are private lab hosts and scratch directories. The helper uses the 5090's default kernel plans unless the separate tuning option is requested.

The [source inventory](sources.json) records the upstream commits, archive and experiment hashes. Recipes removed its tracked lockfile in commit `4777ba3b`. FlashInfer is pinned explicitly for this diagnostic. The lab uses the 1214 checkpoint at `8108c1f477ea07125394e8be834696f6f9b13cfe`. The Python environment has PyTorch 2.14.1+cu132. The qualification driver is a scratch overlay outside the clean archives.
