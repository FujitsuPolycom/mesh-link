# Two RTX 5090s serving one model over gigabit Ethernet

For the 43.9 GiB BF16 model see [Mistral Small 24B on two GPUs](MISTRAL.md).
The single-GPU verification and historical timing table below apply to
the two smaller models.

Run the prepared demo from the workspace root on workstation. The SSH alias
`rtx5090-host` starts one temporary Linux process. Both processes exit on completion.

```powershell
python -B mesh-link/decoder/generate.py "Write a short story about a robot exploring the ocean." --verify --tokens 128
```

The default model is Qwen3-0.6B. Add `--model smol` for SmolLM2-135M-Instruct.
Use `--reps 5` to measure five warm runs, and `--out trial.json` to save
a new file including the prompt. Omit `--verify` to run only the split model.
The prompt including the template and requested output must fit 512 tokens.

## Measured on December 18, 2026

Each comparison used a single greedy sequence and one untimed pass followed
by five repetitions. The table gives median decode tokens/s. The timer starts
after the first output and includes all subsequent token replies up to EOS
or the requested limit. It excludes process startup, model loading, graph
capture, tokenization and prompt processing. The split timer runs on rtx5090-host.
The single-GPU baseline uses the full native decoder on workstation.

| Model | Workload | Prompt / output tokens | Split | Single | Retained |
|---|---|---:|---:|---:|---:|
| SmolLM2-135M | France | 42 / 8 | 579.4 | 661.6 | 87.6% |
| SmolLM2-135M | Sky | 40 / 96 | 440.5 | 483.2 | 91.2% |
| SmolLM2-135M | Story | 46 / 128 | 383.8 | 424.8 | 90.4% |
| SmolLM2-135M | Repeated words | 358 / 18 | 168.1 | 177.5 | 94.7% |
| Qwen3-0.6B | France | 24 / 8 | 488.2 | 562.3 | 86.8% |
| Qwen3-0.6B | Sky | 23 / 69 | 404.9 | 449.9 | 90.0% |
| Qwen3-0.6B | Story | 28 / 128 | 337.7 | 367.1 | 92.0% |
| Qwen3-0.6B | Repeated words | 339 / 24 | 148.8 | 154.1 | 96.5% |

[Raw results](results.json) include all output IDs, timing samples, prompts
and source, weight and executable hashes. The eight comparisons matched all
479 generated token IDs. During untimed replay, the split and single-GPU
decoders also matched 64-bit FNV-1a digests of the BF16 vocabulary logits
at all 1,371 positions including prompt tokens. Digests are regression
checks, not proofs of equality. The CPU Transformers reference independently
matched the chat template and all eight greedy output tokens on the France
prompt for each model. Other prompts compare two placements of the same
native kernels. Both small models failed the last-word instruction equally
in both placements. These tests establish consistency within this workload.

## What runs where

- rtx5090-host runs Debian 13, driver 595.71.05, one RTX 5090, embeddings and
  the first 14 of 28 Qwen layers or 15 of 30 SmolLM2 layers. workstation
  runs Windows 11, driver 610.88, one RTX 5090, remaining layers,
  final normalization, vocabulary projection and greedy selection.
- The standalone Rust executable captures a CUDA graph for each stage
  and reuses the pinned and device buffers from `../native`. Each stage
  owns its KV cache. Each prompt or decode position sends one unchanged
  BF16 residual vector, 2,048 bytes for Qwen or 1,152 for SmolLM2.
  workstation returns a four-byte token ID for each output. The ID replaces
  the transport benchmark's synthetic acknowledgment. Prompt positions
  can overlap across stages before the first output. Decode is serial.
- The direct 1 GbE LAN path uses TCP_NODELAY from rtx5090-host at 192.0.2.10
  to workstation at 192.0.2.11. The Linux worker accepts one connection
  from workstation on an ephemeral port. SSH launches the worker. Use only
  trusted LANs and nonsensitive prompts. Token IDs appear in process
  arguments and the plaintext handshake. No resident daemon is installed.
- This is an experimental pipeline outside the Hyperflare repositories.
  It has no tensor parallelism, batching, speculation or production serving
  API. Both checkpoints fit on one card. The custom kernels and short
  contexts do not predict large-model or Hyperflare performance.

## Rebuild or reproduce

Use Python 3.12 with requests and tokenizers. The independent reference
additionally used CPU PyTorch 2.11.0 and Transformers 5.3.0. The builds
require the Windows MSVC Rust toolchain, Ubuntu WSL Rust with the CUDA
driver library and rtx5090-host's CUDA 13.2 nvcc. Run from this directory.

```powershell
python -B setup.py --check
# Rebuild if the worker directory was cleared or source changed
python -B setup.py
python -B reference.py
python -B validate.py repeat-results.json
```

The setup script pins [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
and [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac).
It checks the original safetensors SHA-256 before packing each stage.
The local checkpoint and generated files live under `../models` and
`cache` on local NVMe. The private temporary directory named in
`cache/peer.txt` holds the executable, kernels and first-stage weights
on rtx5090-host's NVMe-backed /var/tmp so subsequent prompts skip deployment.
No process keeps GPU memory allocated between requests.
