# DeepSeek DSpark over 1 GbE

This isolated component test uses the RTX 5090 on rtx5090-host for the three DSpark layers, shared BF16 vocabulary head and seven sequential Markov proposals. The RTX 4080 SUPER on rtx4080s-host supplies GPU buffers and checks responses. The Spark lab was unreachable. No target decoder, acceptance test, production serving change or live Spark throughput measurement is involved.

## December 18 measurements

| Run | GPU combined | Transfer control | Remote draft p50 / p95 | Extra lookup p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| Untuned [GPU](gpu.json) · [LAN](link.json) | 4.298 ms | 0.356 ms | 4.879 / 5.149 ms | Not run |
| Tuned [GPU](gpu-tuned.json) · [LAN](link-tuned.json) | 1.932 ms | 0.269 ms | 2.230 / 2.439 ms | Not run |
| Tuned repeat [GPU](repeat-gpu.json) · [LAN](repeat-link.json) | 1.938 ms | 0.270 ms | 2.247 / 2.459 ms | 0.168 / 0.175 ms |

The tuned repeat's two 300-sample draft medians were 2.247 and 2.246 ms. Both tuned runs produced the same seven sampled IDs. Four IDs differed from the untuned run. Transfer controls also differed between the untuned and tuned studies, so the GPU timings provide the cleaner comparison. Peak allocated Torch memory was 10.13 GiB in the first tuned run and 9.93 GiB in the repeat. Neither host process reported swap. The repeat logged 2,137,876 KiB RSS on rtx5090-host and 97,864 KiB on rtx4080s-host.

The repeat leaves about 0.337 ms against the historical draft budget. Adding a separate median lookup gives 2.415 ms and leaves 0.169 ms. That sum estimates a rejection round. It was not timed as one transaction. All seven unnormalized corrections agreed with the dense reference at zero tolerance. Normalized values were checked at relative tolerance 1e-6 and absolute tolerance 1e-7. Network replies were checked byte for byte. The timing excludes Spark scheduling, fan-out to other ranks, acceptance and completion of the replacement draw.

With the study's 40.13 ms linear round and unchanged accepted tokens per round, replacing 2.584 ms with these costs would imply roughly 0.4–0.8% higher throughput. A change in acceptance or synchronization could reverse it. Before deployment, replay actual feedback and compare local and remote drafting against the same live prior 4-Spark baseline verifier, requests, sampling policy and cache state.

## Workload

The target side would keep the existing context projection. Each accepted row would send 1,536 BF16 values instead of the three 5,120-wide hidden vectors. The 5090 uses the recipe's existing KV commit, including its native cache format. The transfer preserves the BF16 bytes. The synthetic fixture initializes the 128-row context and replaces the next three slots at positions 128 through 130. It repeats the same positions with two alternative inputs. The benchmark cannot establish multi-turn cache correctness, route diversity or acceptance on real prompts.

The checkpoint declares a default DSpark block size of five. This test explicitly uses seven draft rows for comparison with the historical width-eight verifier. As in the recipe, the first input is the pending token and the remaining six are noise tokens. The Markov sampler uses temperature 1, a fixed seed and no penalties. Each proposal has a full FP32 distribution. This is a component test of the prepared recipe with a standalone b12x session, outside the Helios scheduler.

The December 3 prior 4-Spark baseline study reported 2.286 ms for the draft and 0.298 ms for the Markov head. With feedback projection left on the ring, the approximate remote budget is 2.584 ms. The separate 0.196 ms context measurement used eight rows and included cache work. It is not a direct comparison with the three-row fixture here. This historical threshold is a screening estimate. Hardware, runtime, expert routes and policies differ.

## Checks and timing

* An unsplit context update and a split projection plus commit must produce matching logits. CUDA graph replay must match all 904,960 logits, proposal probabilities, valid flags and IDs at zero tolerance. Replacing the projected feedback must change the logits. Restoring it must recover the reference. The initial untuned default expert reductions varied even between eager forwards. The measured runs use `B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1`.
* GPU values are medians of 21 CUDA-event groups of 30 warmed replays. The combined graph includes the cache commit, three layers, output head and sampling. It excludes feedback projection. The individual timings come from separate captures.
* Each network round downloads 9,232 bytes from rtx4080s-host, sends them to rtx5090-host, uploads to the 5090, runs a draft, returns 56 bytes and uploads them to rtx4080s-host. Inputs include a pending token and RNG offset. Replies carry seven int32 token IDs and their seven FP32 proposal probabilities. A transfer control returns prepared GPU answers. Each mode runs twice with 30 warmups and 300 timed samples per trial. The GPU readback check after every sample falls outside the timer. This includes Python dispatch, TCP and staging. It excludes prompt setup and target work.
* Under rejection sampling, the replacement distribution is proportional to `max(P - Q, 0)`. Positions where the target assigns zero probability have zero correction mass. With a strict 20-token target support, the verifier can request 20 Q values plus a row number (84 request bytes and 80 response bytes). This requires retaining the actual conditional Q for the pending block. A general unfiltered target needs a different protocol. The lookup test uses synthetic target distributions and real Q values. It checks all seven rows against a dense reference, then separately times repeated lookups of rows zero and six. It does not include target-side verification or the final draw.

## Reproduce in this lab

Run `python -B mesh-link/dspark/repeat.py myrun` from workstation to use the staged checkpoint, headers and CUDA Python environment. Add `--tune` to enable b12x autotuning. Use a fresh result name. The two GPU hosts need to be idle. The client builds from the sibling Rust library under WSL, uses a temporary executable on rtx4080s-host and removes it on exit. The server binds an ephemeral port on the rtx5090-host LAN interface for one client. The fixture assumes a trusted lab network and one in-flight request. All model files and caches remain on local NVMe.

Use `python -B mesh-link/dspark/audit.py myrun-gpu.json myrun-link.json` to recompute the summaries offline. The archive pins match [the Qwen lab staging script](../qwen4/prepare.ps1).

| Source | Revision |
| --- | --- |
| DeepSeek-V4.1-Flash-1017 | `1bae0e1088993b9b82de08f59de5be5a34e42170` |
| Core | `f5df933f89d07c4a4a08bd2fb6440d91f3b50627` |
| Recipes | `05d0c86f44132cd848ff2b641e15766fcbe6e7b0` |
| FlashInfer | `69ede0835dd76d2f76d35015b938451f5247760e` |

The model directory holds the original index and config, tokenizer and five [verified shards](weights.sha256). The loader selects 2,401 MTP entries plus the shared embedding and vocabulary matrices. Python 3.12 uses Torch 2.14.1+cu132 and Triton 3.8.0. The isolated run uses the installed liburing runtime and privately extracted matching development headers. Neither the shared environment nor the upstream source archives need changes.
