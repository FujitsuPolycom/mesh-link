# Qwen4 layer 19 to 20 over 1 GbE

For the running 40-layer model and single-GPU comparison, see the
[two-host text runner](full/README.md). The tests here isolate the fused
Hyperflare components using synthetic inputs.

**Component experiment on two RTX 5090s, December 18, 2026.** Sending the
BF16 residual and recomputing the other layer inputs on the receiving GPU
halved the 512-row transfer size and approximately halved measured round-trip
time on this setup. One-row decode savings varied between trials.

## Reproduce on the lab machines

On workstation, use the existing rtx5090-host SSH alias. The trusted LAN path uses
192.0.2.11 and 192.0.2.10. No model server, new network service or
system package installation is required. The one-connection listener exits
after the run. Run from the Hyperflare workspace in PowerShell.

```powershell
Set-Location mesh-link/qwen4
# Skip preparation when using the existing binaries and frame cache.
./prepare.ps1
python -B live.py another-live.json
python -B measure.py another-transport.json
python -B test_results.py -v
```

The runner refuses to overwrite results. The local cache keeps compiled
binaries, a peer path, source archives and frames. The matching temporary
directory on rtx5090-host resides on local NVMe under /var/tmp/models. Inputs
and data are placed in the lab workspace. No upstream branch was published.

The build uses the local post-split repositories, Python with torch,
requests and safetensors, native Windows MSVC Rust and WSL Ubuntu Rust.
The GPU component runs in rtx5090-host's existing b12x-venv with Python 3.13.5,
torch 2.15.0+cu132 and Triton 3.9.0. This differs from the official
Python 3.12 and torch 2.14.1 preparation environment. The test loads
pinned source archives ahead of the installed packages. No official
export, signing, Helios replay or serving qualification was performed.

| Input | Revision |
|---|---|
| [Hyperflare core](https://github.com/NVIDIA/hyperflare-inference/tree/f5df933f89d07c4a4a08bd2fb6440d91f3b50627) | f5df933f89d07c4a4a08bd2fb6440d91f3b50627 |
| [Hyperflare recipes](https://github.com/local-inference-lab/hyperflare-recipes/tree/05d0c86f44132cd848ff2b641e15766fcbe6e7b0) | 05d0c86f44132cd848ff2b641e15766fcbe6e7b0 |
| [FlashInfer and b12x](https://github.com/local-inference-lab/flashinfer/tree/69ede0835dd76d2f76d35015b938451f5247760e) | 69ede0835dd76d2f76d35015b938451f5247760e |
| [Qwen4-35B-A3B-NVFP4](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4/tree/79ff2f57e1debb9133b79db88fccacb63019268c) | 79ff2f57e1debb9133b79db88fccacb63019268c |

## What crosses the boundary

The Qwen4 recipe maintains four 2,048-wide BF16 residual streams. Its
[staged decoder](https://github.com/local-inference-lab/hyperflare-recipes/blob/05d0c86f44132cd848ff2b641e15766fcbe6e7b0/hyperflare_recipes/recipes/qwen38/staged.py#L306-L318)
also carries a normalized tensor or a prefetched mixed input and four
injection values. These choices depend on the actual fused path.

| SM120 path exercised | Full state per row | Residual per row |
|---|---:|---:|
| Fused decode, 1–32 selected rows | 20,488 B | 16,384 B |
| Fused prefill, 64–4,096 selected rows | 32,768 B | 16,384 B |

[probe.py](probe.py) uses the production Qwen4 geometry, carry specifications,
normalization gain, packed projection, decode PDL chain and prefill Triton
combine/normalize implementation. The receiving graph adds a negative-zero
block to the already rounded residual with zero injection logits. This reuses
the same normalization and mixing arithmetic. It needs the following mixer
weights on the receiving device. The producer still performs the original
fused work in the diagnostic. Skipping redundant arithmetic there needs
separate verification.

The nine tensors from layer 20 include the attention and MLP hyperconnection
weights and router matrix. Upstream residuals, expert outputs, gates and
injection inputs are synthetic. Decode uses an identity attention-block
fixture between mixers and a router projection. Prefill checks a downstream
projection. The test does not run GDN, QSA, expert routing, the KV cache, a
tokenizer or the 40-layer model. An independently captured full-state control
checks every output byte. The harness overwrites the producer's input and
output buffers before consumer replay. Each case also changes one residual
element and requires a downstream mismatch. A zero-filled row is not an
inactive-row lifecycle test.

[GPU results](verified.json) cover three input seeds each at 1, 4, 8, 16,
32, 64, 128, 512, 2,048 and 4,096 rows. Every reconstructed output matched
and all 30 corruption controls detected a difference. This is measured
equivalence for those inputs. Other kernels and hardware need their own
checks, including SM121, paths above 4,096 rows, speculative taps, offload
prediction, row sharding, TP reductions and auxiliary state.

## Measured transport and receiver cost

workstation sends saved layer-boundary frames from GPU memory. rtx5090-host uploads the
frame, replays the receiver graph, saves the resulting tensors on GPU and
acknowledges completion. The receiver compares every saved byte to the
full-state reference outside the timer. Timing includes the four-byte reply,
pinned staging, TCP and the consumer work in both modes. The frame producer
is outside this interval. Four trials per size alternate the order. Each
run verified 6,920 frames including warmups and both modes.

| Rows | Timed frames per mode per run | Full mean, runs 1 / 2 | Residual mean, runs 1 / 2 |
|---:|---:|---:|---:|
| 1 | 2,400 | 546 / 623 µs | 541 / 532 µs |
| 4 | 600 | 1.114 / 1.174 ms | 0.949 / 1.007 ms |
| 32 | 96 | 5.992 / 6.087 ms | 4.950 / 4.957 ms |
| 64 | 36 | 18.70 / 18.86 ms | 9.60 / 9.75 ms |
| 512 | 12 | 148.62 / 149.45 ms | 74.30 / 75.57 ms |

[Live run 1](live.json) and [live run 2](live-repeat.json) contain all
timed samples. The second runner fixed the console summary to avoid
subtracting reconstruction twice. Both live JSON results report the actual
round-trip differences. One of the eight one-row trial pairs regressed by
3.8 µs. [Transport only](network-repeat.json) uses the opposite direction,
rtx5090-host to workstation, and excludes receiver reconstruction. Its estimated saving
is separate from the live measurements.

A [third run after rebuilding](rebuild-check.json) verified another 6,920
frames. The 512-row means were 149.06 ms and 74.68 ms. Across all three
live runs, 20,760 frames passed including warmups. The local evidence tests
recalculate the summaries, check the recorded source hashes for the repeat
and rebuilt runs, and reject a deliberately incomplete trial matrix.

## Integration boundary

Native Hyperflare integration still needs a prepared 40-layer decoder using a real prompt and its
own KV and recurrent state. Compare execution with an explicit copy at the
layer boundary against the same uninterrupted forward for prompt tails,
continuation and decode. Validate output logits, state and cache ownership.
An independent two-host graph execution contract needs owner approval
before it is introduced into Hyperflare. The local experiment introduces
no new serving operation.
