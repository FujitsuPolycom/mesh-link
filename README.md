# mesh-link

Experimental studies on offloading LLM speculative drafters, pipeline stages, and layer activations over commodity **1 GbE and direct 10 GbE Ethernet** across **NVIDIA DGX Spark (GB10)** clusters and **RTX 5090 / RTX 4080 SUPER** hosts.

## Related Public Offload Work

- **Offloaded Vision Encoders:** [flare-local-inference#102](https://github.com/FujitsuPolycom/flare-local-inference/pull/102) · [hyperflare-recipes#39](https://github.com/FujitsuPolycom/hyperflare-recipes/pull/39)
- **Remote Engram Server & Diskless Client:** [flare-local-inference#90](https://github.com/FujitsuPolycom/flare-local-inference/pull/90)
- **Gemma 4 `--offload-ple`:** [hyperflare-recipes#37](https://github.com/FujitsuPolycom/hyperflare-recipes/pull/37)
- **Persistent NVMe KV Context Cache:** [FujitsuPolycom/sparkcache](https://github.com/FujitsuPolycom/sparkcache) · upstream Hyperflare Selene disk offload ([hyperflare-inference#497](https://github.com/NVIDIA/hyperflare-inference/pull/497), [hyperflare-inference#734](https://github.com/NVIDIA/hyperflare-inference/pull/734))

---

## Executive Findings

### 1. Offloaded Speculative Drafter (`4× DGX Spark GB10 ↔ RTX 5090`, DeepSeek-V4.1-Flash, 7-candidate greedy)

Moving the 3-layer DSpark drafter off a 4-Spark TP4 verifier onto an RTX 5090 over 1 GbE vs. a direct 10 GbE cable ([full route report](dspark/ring03/routes/README.md)):

| Placement / Link | 384-token List Decode | Delta vs Local | End-to-End tok/s | Full 8-Row Exchange (p50) | RTX 5090 Worker (p50) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local on 4× GB10 Sparks | **165.65 tok/s** | — | 150.95 | — | — |
| Remote RTX 5090 over **1 GbE LAN** | **157.11 tok/s** | **−5.2%** | 143.74 | 2.758 ms | 2.122 ms |
| Remote RTX 5090 over **Direct 10 GbE** | **157.35 tok/s** | **−5.0%** | 143.62 | 2.514 ms | 2.122 ms |

* All 18 list runs produced identical 384-token IDs.
* Upgrading from 1 GbE to direct 10 GbE shaved only **0.245 ms** off the full 8-row (`24,592 B → 32 B`) exchange (`2.758 ms → 2.514 ms`); **2.122 ms** of the exchange was the RTX 5090 draft worker itself. Local drafting retains a ~5% speed lead when VRAM is unconstrained.

### 2. VRAM / KV Capacity Saved on `3× GB10` (TP3)

On a 3-Spark TP3 Hyperflare deployment, dropping the local 3-layer DSpark draft backbone and draft-specific heads while keeping only the lightweight feedback projections freed **2.59 GiB per Spark** (`96.133 → 93.546 GiB` Torch-allocated per rank, **~7.8 GiB cluster-wide**; [capacity measurements](dspark/ring03/routes/README.md#three-physical-gb10s)).

### 3. Overnight TP3 Stability (`3× GB10 ↔ RTX 5090` over 1 GbE)

An overnight endurance soak verified a single RTX 5090 supplying 7-candidate greedy drafts to three GB10 Sparks across interleaved sessions ([overnight report](dspark/ring03/tp3/night-20261218/README.md)):

* **10,246** completed requests and **648,976** output tokens across **3,415** cycles.
* **857 / 857** exact target-only parity checks passed (`0` differing continuations).
* **1,485,960** replayed proposal IDs matched `100%` (`70.89%` live draft acceptance; `0 KiB` process swap across all hosts; median `2.18 ms` RTX 5090 worker call).
* Interleaved 2-session and 4-session aggregate throughput averaged **38.38** and **36.94 tok/s** respectively (including prompt processing).

### 4. Why Hidden-State MTP Lookahead Hurt (`149.2 → 116.7 tok/s`)

Attempting to hide Ethernet RTT via asynchronous lookahead on the 5-candidate DSpark drafter **regressed** 384-token decode from **149.16 tok/s** (local) / **141.43 tok/s** (synchronous 1 GbE remote) down to **116.71 tok/s** (`256 → 317` verifier rounds; [pipeline report](dspark/ring03/pipeline/README.md)):

* Hidden-state MTP / DSpark drafters depend tightly on committed target hidden-state feedback (`3,072 B/tok` projected BF16 for DeepSeek DSpark; `16 KiB/tok` BF16 residual for Qwen4) to repair draft history every round.
* Guessing ahead without the verifier's committed bonus token and hidden states drops acceptance enough that extra verification rounds outweigh the saved RTT.
* **Takeaway:** Over commodity Ethernet, **independent token-ID-only drafters** (carrying tens of bytes instead of multi-KiB hidden states) or **once-per-image vision encoder offload** are far better architectural fits than tightly coupled hidden-state MTP lookahead.

### 5. Qwen4-35B-A3B MTP Offload (`RTX 5090 ↔ RTX 4080 SUPER` over 1 GbE)

Nsight Systems tracing on a native single-5090 Qwen4-35B-A3B W4A16 Flare deployment ([offload study](offload-study/README.md)) showed:

* The local MTP draft span accounts for **12.9%** of coding decode (`345 tok/s` median) and **8.0%** of story decode (`274 tok/s` median).
* One `16 KiB` BF16 residual round trip over 1 GbE (`372 µs` p50) plus one 4080S output-head read sweep (`418 µs` vs. `176 µs` on 5090) already exceeds the local draft span (`~790 µs` before draft layers or sampling). Keep hidden-state MTP co-located on the target GPU.

### 6. Two-5090 Pipeline, Boundary Reconstruction & 1 GbE TCP Microbenchmarks

* **Two-5090 BF16 Mistral-24B split** ([`decoder/MISTRAL.md`](decoder/MISTRAL.md)): Split a `43.9 GiB` BF16 model across two 32 GB RTX 5090s over 1 GbE (`10 KiB`/position per exchange).
* **Qwen4-35B boundary reconstruction & CUDA graph replay** ([`qwen4/README.md`](qwen4/README.md), [`qwen4/full/speed/README.md`](qwen4/full/speed/README.md)): Recomputing layer inputs from the BF16 residual cut a 512-row exchange from **149 ms to 75 ms**, reaching **40.8 tok/s** split vs. `~51 tok/s` single-card in that prototype runner (compared to `329 tok/s` code / `252 tok/s` prose on the separate optimized single-5090 [native Flare baseline](native-flare/README.md)).
* **1 GbE TCP handoff microbenchmarks** ([`tcp-handoff/README.md`](tcp-handoff/README.md), [`native/README.md`](native/README.md)): Measured exact round-trip latency for `4 B`–`1 MiB` payloads (`228 µs`–`574 µs` for 1–4 BF16 rows in Python; `98 µs`–`739 µs` with CUDA pinned staging in Rust) with zero byte mismatches across all verified exchanges.

See [FINDINGS.md](FINDINGS.md) for the complete chronological lab summary, including confidence-gated three-path branching (`+9.6%` / `+11.8%`), moving per-step decisions onto RoCE (`+28.0%`, `+41.5%` combined), TailSkip sampled decoding (`+19.0%`), deterministic history selection, and encoder-only prefill.

---

## Repository Index

| Path | Scope |
| --- | --- |
| [FINDINGS.md](FINDINGS.md) | One-page summary of every experiment, speedup, and boundary |
| [tcp-handoff/README.md](tcp-handoff/README.md) | 1 GbE Python TCP activation-handoff microbenchmarks (`handoff.py`, `pair.py`, `analyze.py`, `test_handoff.py`, `blocks.json`) |
| [native/README.md](native/README.md) | Rust + CUDA pinned-memory 1 GbE handoff benchmark (`native/src/`) |
| [decoder/MISTRAL.md](decoder/MISTRAL.md) · [decoder/README.md](decoder/README.md) | Two-5090 1 GbE pipeline split for BF16 Mistral-24B (`decoder/src/`, `decoder/decoder.cu`) |
| [qwen4/README.md](qwen4/README.md) · [qwen4/full/README.md](qwen4/full/README.md) · [qwen4/full/speed/README.md](qwen4/full/speed/README.md) | Qwen4-35B boundary reconstruction, split runner, and CUDA graph replay |
| [native-flare/README.md](native-flare/README.md) | Single-5090 native Hyperflare Qwen4-35B-A3B MTP baseline |
| [offload-study/README.md](offload-study/README.md) | Qwen4-35B MTP offload feasibility (`RTX 5090 ↔ RTX 4080S` over 1 GbE, Nsight traces, `head.cu`, Rust probe) |
| [dspark/README.md](dspark/README.md) | DeepSeek-V4.1-Flash DSpark isolated component & 1 GbE draft benchmark (`dspark/src/`, `draft.py`, `wire.py`, `audit.py`) |
| [dspark/ring03/README.md](dspark/ring03/README.md) | Live 4× GB10 Spark + RTX 5090 5-candidate baseline |
| [dspark/ring03/routes/README.md](dspark/ring03/routes/README.md) | **1 GbE vs. Direct 10 GbE** 7-candidate comparison & **3× GB10 VRAM capacity** check |
| [dspark/ring03/pipeline/README.md](dspark/ring03/pipeline/README.md) | 5 vs. 7 candidate sweeps, pinned buffers, and lookahead regression analysis |
| [dspark/ring03/tp3/README.md](dspark/ring03/tp3/README.md) | **3× GB10 Hyperflare verifier + remote RTX 5090** suite: [overnight soak](dspark/ring03/tp3/night-20261218/README.md), [branching](dspark/ring03/tp3/branch-test/README.md), [confidence gating](dspark/ring03/tp3/confidence-test/README.md), [RoCE decisions](dspark/ring03/tp3/link-test/README.md), [TailSkip sampling](dspark/ring03/tp3/tail-test/README.md), [deterministic selection](dspark/ring03/tp3/fast-live/README.md), [recipe prefill](dspark/ring03/tp3/hf-1024/README.md), [encoder-only prefill](dspark/ring03/tp3/hf-encoder1024/README.md), [tuned worker](dspark/ring03/tp3/hf-draft-tuned/README.md), and [standalone API](dspark/ring03/tp3/hf-api/README.md) |

---

## Offline Verification

All offline unit tests and receipt audits run without GPU hardware:

```sh
python -B test_handoff.py -v
python -B analyze.py blocks.json --rate 400 --retain 0.9
python -B offload-study/audit.py
python -B dspark/audit.py gpu-tuned.json link-tuned.json
python -B -m unittest discover -s dspark/ring03 -p "test_pipeline.py" -v
python -B native-flare/test_bench.py -v
```

> **Note on public scrubbing:** Private LAN addresses have been replaced consistently with RFC 5737 documentation ranges (`192.0.2.x`, `198.51.100.x`), internal hostnames with neutral identifiers (`spark-0`–`spark-3`, `rtx5090-host`, `rtx4080s-host`, `workstation`, `gpu-server`), and multi-megabyte raw per-rank event dumps/logs have been omitted to keep the repository compact. All measured numbers, latency distributions, token counts, and parity receipts are preserved verbatim.
