# Qwen4-35B-A3B on two RTX 5090s

For the faster streaming implementation, run
`python -B mesh-link/qwen4/full/speed/chat.py` from the workspace root.
See [CUDA replay and matched benchmarks](speed/README.md). The original
eager implementation below is the numerical and timing control.

Run from the workspace root on workstation. The default sends exactly one
BF16 residual vector per model position over the 1 GbE LAN. The prompt
including templating plus requested output must fit 512 tokens.

```powershell
python -B mesh-link/qwen4/full/generate.py "Name the four planets closest to the Sun, in order. Only list the names." --tokens 24
```

Pass several quoted prompts to amortize model loading. Add `--verify` for
an additional unsplit control on rtx5090-host or `--single-only` for that control
alone. The optional `--out` path must be new and stores prompt text and
token IDs. The program prints the response after generation. Both workers
exit and release GPU memory after the request group. This is a trusted LAN
experiment. SSH controls the peer, and the direct activation link is plaintext.
No persistent server or firewall change is required.

## Measured scope

The [validation run](validation.json) compared the same eager decoder on
one GPU and two placements of the layer-20 input mixer. All four prompts
matched the control for both transfers, covering 135 output tokens per
mode. SHA-256 over the BF16 vocabulary logits at each generated position
matched. The hashes of every stream of activation bytes also matched at
the sender and receiver. The two long answers reached their 64-token limit.

| Prompt | Output tokens | Unsplit tok/s | Send mixed state tok/s | Send residual tok/s |
|---|---:|---:|---:|---:|
| France | 2 | 4.81 | 5.53 | 6.33 |
| Arithmetic | 5 | 4.75 | 6.22 | 6.02 |
| Explain inference over Ethernet | 64 | 4.97 | 6.16 | 6.24 |
| Story | 64 | 5.03 | 6.39 | 6.32 |

Decode excludes the first token. Rates include diagnostic host synchronization
and hashing. These are single observations with alternating order, different
host environments, and PyTorch fallbacks for recurrent attention and convolution.
They do not establish a throughput improvement. In the split test, PyTorch
peak allocated device memory was 11.17 GiB on rtx5090-host and 11.16 GiB on workstation.
The single-host control peaked at 22.25 GiB. These counts exclude the host
embedding table, driver allocations and unrelated GPU users.

## What runs

- rtx5090-host runs layers 0–19, input embeddings and the n-gram table. workstation runs
  layers 20–39, the final mixer, vocabulary head and greedy selection under
  Ubuntu WSL. Each host retains its own recurrent and attention caches.
- The full comparison sends four 2,048-wide BF16 residual streams plus the
  2,048-wide mixed input and four injection weights. The default calculates
  that mixer on the receiver from the residual alone. This reduces 20,488
  bytes to 16,384 per position. The four prompts together sent 6,064,448
  versus 4,849,664 activation bytes. Token replies cost another four bytes
  each. These figures exclude protocol framing and startup.
- The model uses the [pinned NVFP4 checkpoint](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4/tree/79ff2f57e1debb9133b79db88fccacb63019268c)
  and Transformers 5.23.0 Qwen4Exp text layers. The runner uses Hyperflare's
  Qwen configuration adapter and reference NVFP4 decoding for selected n-gram
  rows, a custom SM120 selected-expert kernel, and PyTorch MXFP8 activation
  rounding and BF16 projections. The wire adds no quantization. A single
  text turn uses the compatibility template with reasoning off. No vision,
  tools, speculative decoding, multi-user scheduler or prefix sharing.
- This is a standalone diagnostic. It does not run an exported Hyperflare
  core or imply equivalence with Helios, a vendor inference engine, or
  production b12x arithmetic. The [separate component test](../README.md)
  uses the production fused kernels. Its normalized prefill payload is
  different from this model's eager mixed-input control.

## Reproduction

The lab setup uses rtx5090-host's existing b12x Python environment (Python 3.13.5,
torch 2.15.0+cu132) with private Transformers dependencies, native Windows
Python and tokenizers, and workstation's existing Ubuntu WSL hf-main Python
environment (torch 2.14.1+cu132). Local checkpoints live on S: NVMe and
the peer's /var/tmp/models. Windows reads the combined second-stage file
from local NVMe and streams it to the WSL worker over stdin. The pack
stores original tensor bytes with per-layer hashes. Its measured SHA-256
was `c5cfde00c5f7b816c0d905b821583f899dc9b9cc5e59a6ebb05c50731c17b4cd`.

```powershell
Set-Location mesh-link/qwen4/full
python -B test_validation.py -v
python -B verify.py repeat.json
```

The first command checks recorded data and runtime source hashes offline.
The second executes a new single-host run and eight distributed generations.
For the existing checkpoint, `python -B provision.py` rebuilds the expert
module and deploys worker sources. A fresh lab deployment requires
`../prepare.ps1` first, then `python -B provision.py --deps --fetch --repack`.
Reserve at least 36 GiB of free local NVMe on rtx5090-host plus headroom and
22 GiB on workstation for staging. The fetch verifies all nine shard SHA-256s
in [files.json](../files.json). Use this trusted experiment on the two
configured machines only. Earlier control.json and split.json are initial
smoke runs. The paired comparison above uses validation.json.
