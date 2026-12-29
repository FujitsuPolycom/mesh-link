# Mistral Small 24B on two GPUs

Run from the Hyperflare workspace on workstation. The Linux peer is rtx5090-host.
Each request starts two processes, loads the weights, captures CUDA graphs
and exits after decoding. The first pass checks that generation is repeatable.
Use nonsensitive prompts on a trusted LAN. The handshake includes prompt
IDs in plaintext and process arguments.

```powershell
python -B mesh-link/decoder/generate.py "In two sentences, explain how a telescope works." --model mistral --tokens 96
```

Use `--verify` to run both placements and compare output token IDs and
a 64-bit FNV-1a digest of every prompt and decode position's full BF16
vocabulary logits. This reloads the second placement. `--reps 3` runs
three timed repetitions of the primary placement after warmup.
Use `--out example.json` to save a new report with the prompt.

## Placement and precision

The [original checkpoint](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501/tree/8f4e4ef338fcc155464a42e15580e27a3bc91dd9)
has 47,144,806,400 bytes across 363 BF16 tensors. Each machine reads
its own stage from local NVMe into one resident GPU allocation in
16 MiB chunks using the pinned state buffer. Per-layer KV storage
stays on the GPU that owns the layer. The Windows and Linux workers
use the same SM120 CUDA module.

| CLI model | rtx5090-host layers | workstation layers | rtx5090-host weights | workstation weights |
|---|---|---|---:|---:|
| `mistral` | 0–19 | 20–39 | 21.95 GiB | 21.95 GiB |
| `mistral21` | 0–20 | 21–39 | 22.99 GiB | 20.92 GiB |

The first stage embeds the prompt. The second stage applies the final
normalization, vocabulary projection and greedy selection. Each processed
position sends one 5,120-element BF16 vector (10 KiB) to workstation and each
generated token returns a four-byte ID. Only the model's original activation
precision crosses the link. This is serial pipeline decode, one request at
a time. The Mistral context limit is 4,096 tokens including the template and requested
output. The chat template uses an explicit short system message and the
checkpoint's Tekken split pattern. No free-form system messages, tools,
sampling, batched serving or speculative decoding are implemented.

## Provisioning and checks

Use the Windows and WSL build dependencies in [the decoder guide](README.md).
Both machines need Python 3.11 or newer with requests. workstation also uses
tokenizers, and the independent template test needs Jinja2 and tiktoken.
The rtx5090-host worker and shards are in a private directory recorded by
`mesh-link/decoder/cache/mistral-peer.txt` under /var/tmp/models.
Local shards live in `mesh-link/models/Mistral-Small-24B-Instruct-2501`.
Run from the workspace root.

```powershell
python -B mesh-link/decoder/setup_mistral.py --check
python -B mesh-link/decoder/test_mistral.py -v
python -B mesh-link/decoder/validate_mistral.py new-results.json
```

A fresh deployment uses `python -B mesh-link/decoder/setup_mistral.py`.
It fetches only the ten indexed shards, verifies SHA-256 for each one and
exchanges just the layer-20 tensors needed on both machines for the two
placements. The maps list source shards, offsets and byte counts in decoder
order. The quick check verifies executable and kernel hashes, shard sizes
and stage totals. Use full setup to recompute the weight checksums.
Allow at least 25 GiB of free local disk space per host for a fresh setup.

The workers time from graph-ready state. Decode tokens/s excludes the first
output token, weight loading, capture and the untimed logit check. The
`split_wall_seconds` field includes setup and repeated inference for that
placement. The two placements share the same kernels, so agreement checks
the split and transport and does not establish parity with a separate full
implementation. This standalone test does not change Hyperflare serving.

## Sustained generation

Run from the workspace root. These commands use a fresh journal prompt of
the requested token length, request a 512-token story and record each
decode step. Choose new output filenames. On both hosts, the verification
pass and the measured pass start at position zero and overwrite the prefix.
The two passes must produce identical token IDs.

```powershell
python -B mesh-link/decoder/sustain.py trial-short.json 128
python -B mesh-link/decoder/sustain.py trial-medium.json 1024
python -B mesh-link/decoder/sustain.py trial-long.json 3584
```

The first-stage timer includes the first token reply. Prompt throughput
divides the full tokenized prompt length by that interval. The second
stage separately timestamps each 128 prompt tokens before the first
generated token. Decode starts after the first reply. For a 512-token
response this gives seven windows of 64 steps and a final window of 63.
The reported first-token latency is inside the loaded engine. The CLI
also loads both stages, runs verification and waits for the full response
before printing. Use the JSON field `split_wall_seconds` for total time.

The [short arithmetic check](mistral-math.json) and [128-token story](mistral-story.json)
used the 512-position build and verified two different layer placements.
The extended-context benchmark uses the 20/20 placement alone. The raw
files identify their source and binaries by hash.

### Measured with one warmup and one timed pass on December 18, 2026

| Prompt tokens | First token | Prompt tok/s | Decode tok/s | First 64 → last 63 steps, tok/s | CLI wall time |
|---:|---:|---:|---:|---:|---:|
| [128](sustain-128.json) | 2.01 s | 63.70 | 27.08 | 30.92 → 24.07 | 49.4 s |
| [1,024](sustain-1024.json) | 20.70 s | 49.48 | 18.06 | 19.70 → 16.66 | 106.0 s |
| [3,584](sustain-3584.json) | 126.94 s | 28.23 | 9.15 | 9.47 → 8.90 | 374.1 s |

All three runs generated the full 512 requested tokens. Both hosts and
the two passes agreed on the token IDs. The prompts share an instruction
and use different lengths of a generated expedition journal. This test
does not establish performance under concurrent requests or larger contexts.

The long prompt sends 35 MiB of forward payload. The ideal 1 GbE
serialization time is 0.294 s. Each stage runs a full one-token graph
for every input position. The final stage also computes a vocabulary
projection for each position. Attention reads a growing cache. The
[isolated kernel check](attention-probe.json) timed 20 consecutive
attention launches per host using CUDA events and synthetic BF16 data
with the same module. The sum of the per-host medians rose from 1.23 ms
at 128 positions to 84.30 ms at 4,096. This is a kernel timing experiment,
not a decomposition of the live inference measurements. To repeat, run
`probe_attention.py` with the working directory containing `mistral.cubin`
on each idle GPU host.
