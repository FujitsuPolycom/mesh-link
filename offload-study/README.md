# Qwen4 speculative drafting on a second GPU

**Recommendation.** Keep this checkpoint's MTP drafter with the target on
rtx5090-host. A separate small model that works ahead using token IDs alone merits
a different experiment. The current data shows no speed advantage for moving
the existing MTP step to rtx4080s-host over 1 GbE.

## Native workload

The [native Flare installation](../native-flare/README.md) uses a signed
GB202 TP1 Qwen4-35B-A3B W4A16 core at revision
0580d86d36ef07f1feb54a348e064fa1ba627677 with up to five MTP drafts.
Six warmed single-client requests on December 18, 2026 used temperature zero,
reasoning off, 512 generated tokens and zero cached prompt tokens. The
[prompts and counters](live.json) use the same document IDs as the previous
coding and story benchmark. Native speculation stayed enabled.

| Workload | Decode median (range), tok/s | Rounds | Accepted / offered | Output tokens per round | Most frequent draft count |
|---|---:|---:|---:|---:|---:|
| Coding | 345 (340–355) | 645 | 888 / 1,317 | 2.38 | 2 in 599 rounds |
| Story | 274 (270–275) | 942 | 591 / 1,043 | 1.63 | 1 in 877 rounds |

The first committed token of each response is outside the decode rounds.
One round emits the accepted prefix and one target token. A depth of five
is a ceiling, not a promise that each round proposes five tokens.

## How much time could move

[Nsight Systems trace](spans.json) on the same GPU, same executable, same
signed core, private port and same draft limit. The trace uses a different
pair of 41-token prompts and 160 outputs each. [Trace counters](profiled.json)
account for all 149 launches with speculative sampling and all 289 drafts.
For each correlation ID, [extract.py](extract.py) measures the GPU elapsed
span from the first draft metadata pack through the last proposal sampling
kernel before target validation. This includes gaps inside the chain. It
excludes initial setup, verification, acceptance, and the final update of
draft history using committed target states.

| Drafts | Launches | Median draft span | Median whole graph | Median final draft-state update |
|---|---:|---:|---:|---:|
| 1 | 18 | 0.428 ms | 6.360 ms | 0.097 ms |
| 2 | 124 | 0.864 ms | 7.241 ms | 0.097 ms |
| 5 | 2 | 2.160 ms | 9.042 ms | 0.101 ms |

Weighting those per-width medians by the unprofiled round counts gives
**12.9% of coding decode and 8.0% of story decode**. If that entire draft
span disappeared with unchanged acceptance and no new cost, the projected
throughput gain would be 14.8% and 8.6%, respectively. These are optimistic
scenarios. [NVIDIA's node tracing guidance](https://docs.nvidia.com/nsight-systems/UserGuide/)
notes that individual graph-node tracing adds overhead. For example, the
width-three traced graph median was 7.24 ms versus 6.83 ms mean GPU time on
the unprofiled coding workload. No timing adjustment was applied.

## Direct link and output projection

The [native TCP benchmark](src/main.rs) sent varying synthetic data directly
between the RTX 5090 and RTX 4080 SUPER across the 1 GbE LAN. CUDA downloads
and uploads at both endpoints, pinned storage, one in-flight exchange and
a synthetic GPU-resident reply are included. No model computation is
included. All 12,600 exchanges including warmup passed exact device readback.
The [raw link data](link.json) records four trials alternating size order.

| Request from rtx5090-host | Reply | p50 | p95 |
|---|---:|---:|---:|
| 16 bytes of token metadata | 20 bytes | 98 µs | 103 µs |
| One 16 KiB residual + 16 bytes | 20 bytes | 372 µs | 391 µs |
| Two residuals + 16 bytes | 20 bytes | 563 µs | 569 µs |
| Three residuals + 16 bytes | 20 bytes | 739 µs | 951 µs |
| One residual + 16 bytes | One FP32 vocabulary vector | 9,131 µs | 9,469 µs |

The [read probe](head.cu) streams 286,064,640 bytes, modeling 248,320 by
2,048 four-bit weights plus one byte of scales per 16 weights. It uses
synthetic data, a device-side reduction per thread, 400 warmup sweeps and
15 groups of 40 sweeps. Median time per sweep was [418 µs on rtx4080s-host](head-rtx4080s.json)
and [176 µs on rtx5090-host](head-rtx5090.json). The traced NVFP4 output projection
took 176 µs median on rtx5090-host. The sweep is a bandwidth proxy, not a measured
4080 MTP execution time or a mathematical lower bound.

Even one feedback row plus one 4080 sweep would cost about 790 µs on a
serial path, before the draft network or sampling. Two serial draft
sweeps and a two-row exchange would cost about 1.40 ms. Row counts depend
on previously committed tokens, independently of the next draft count.
A 32,768-token cold prompt would need 512 MiB of feedback if each residual
crosses once, or at least 4.29 s at line rate before overhead. The native
server measured 1.57 s to the first token at this length.

## Where a remote helper might work

[Hyperflare's MTP transaction](https://github.com/NVIDIA/hyperflare-inference/blob/f5df933f89d07c4a4a08bd2fb6440d91f3b50627/docs/mtp-design.md)
requires the true target hidden state to repair draft history. The next
exact MTP round cannot simply start on guesses from the previous round.
Even when all proposals match, the target's bonus token is still unknown.
For story rounds with one offered draft, 339 of 877 offers were rejected.
A remote worker predicting only the all-accepted branch loses at least
that much work on those rounds. The measured signed core combines draft,
verification and commit. It offers no external draft-provider switch.

An independent drafter with the exact target vocabulary could propose
token IDs for greedy verification while the target works. Reproducing
today's proposal volume alone requires about 298 candidate tokens/s for
coding and 186 for stories, before any discarded work. Measure **useful
proposals available before verification** and accepted tokens per second.
The naive stochastic scheme sending a full probability vector per proposal
is too expensive on this link. Correct stochastic alternatives need an
explicit acceptance and correction protocol.

## Reproduction

Run `python -B audit.py` from this directory to regenerate the [summary](summary.json)
from the saved observations without touching either host. `live.py NEW.json`
uses the existing native service. The native benchmark builds in Ubuntu WSL
with `LIBRARY_PATH=/usr/lib/wsl/lib cargo build --release --locked --offline`,
then runs from workstation with `python -B link.py NEW.json`. Compile head.cu
with nvcc -O3 --cudart=static and -arch=sm_89 for rtx4080s-host or -arch=sm_120 for
rtx5090-host. Use idle GPUs and local NVMe scratch. Both hosts retained their
existing drivers and services.

**Maintenance window required for trace_run.py.** It temporarily stops
the known Flare service, uses command-db to launch a private Nsight run
on port 18082, checks the actual process argv, then restores the normal
service in a finally block. Do not run it during someone else's requests.
The private instance warned about saving the scheduler cost cache on
shutdown. It exported both the .nsys-rep and SQLite trace. The path stem
is in profiled.json. Run `python3 extract.py PATH_STEM` there for the
per-launch records. Keep the earlier trace artifacts when re-running.
