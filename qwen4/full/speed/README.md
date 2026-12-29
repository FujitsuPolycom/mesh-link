# Qwen4 CUDA replay on rtx5090-host and workstation

From the Hyperflare workspace on workstation, start a streaming session.

```powershell
python -B mesh-link/qwen4/full/speed/chat.py
```

Enter a prompt after both workers report ready. Each prompt starts an
independent sequence. Weights and captured graphs stay resident across
requests. Use `/quit` to release both GPUs. This runs on the same trusted
1 GbE LAN as the [original diagnostic](../README.md). The interstage link
is plaintext. It has no service endpoint or unattended daemon.

For a single request, add a quoted prompt. Use several quoted prompts
to reuse the same session. The output limit defaults to 96 tokens. The
tokenized prompt with its template plus requested output must fit 512.
The optional `--verify` runs the original unsplit decoder on rtx5090-host first,
then loads the two replay workers and checks every token and logit hash.
The optional `--out` saves input and output IDs and timing samples.

```powershell
python -B mesh-link/qwen4/full/speed/chat.py "Explain how a rainbow forms." --tokens 128
```

## Matched measurements

December 18, 2026, Qwen4-35B-A3B-NVFP4, batch one, greedy text, two
RTX 5090s with layers 0–19 on rtx5090-host and 20–39 on workstation. The single-GPU
control runs all 40 layers on rtx5090-host. Every split request transfers the
same 16 KiB of BF16 activations per position and one four-byte reply per
generated token. Both modes use the same checkpoint, expert CUDA binary,
runtime, network, request order, and per-token SHA-256 instrumentation.

| Placement | Prompt | Eager tok/s | Replay tok/s | Eager first token | Replay first token |
|---|---|---:|---:|---:|---:|
| Two GPUs | Ethernet explanation | 6.50 | 41.10 | 374 ms | 254 ms |
| Two GPUs | Robot story | 6.58 | 40.49 | 422 ms | 235 ms |
| One GPU | Ethernet explanation | 5.17 | 50.75 | 440 ms | 218 ms |
| One GPU | Robot story | 5.18 | 50.89 | 499 ms | 218 ms |

Each cell is the median of three warmed requests generating 64 tokens.
Decode excludes the first token. The six split replay rates ranged from
40.11 to 41.56 tok/s. Their median was 40.80 tok/s versus 6.53 for
eager execution. First-token timing starts on the loaded first stage.
It excludes worker startup, loading, graph capture and initial warmup.
The benchmark harness records results after decoding. The interactive
runner also streams each ID to the console.

In a separate [streaming run](session-verified.json), the two workers
reported ready after 20.5 s of loading, synchronization and warmup. A
363-token prompt plus 149 generated tokens filled the supported window.
Time to first token was 474.8 ms, and the next 148 steps averaged
46.95 tok/s. The same short prompt before and after the long request
returned identical token IDs and logit digests. All three requests matched
the original unsplit eager control. This is one session, separate from
the six timed generations above.

The nine requests in each placement and mode produced 393 tokens. The
token IDs and vocabulary-logit hashes matched the stored control.
The BF16 handoff hashes matched between eager and replay across all
nine split requests. Peak GPU memory allocated by PyTorch changed from
11.17 and 11.16 GiB to 11.19 and 11.94 GiB on rtx5090-host and workstation.
These figures exclude driver allocations and the host embedding tables.

## Execution and coverage

The [instrumented profile](profile.json) recorded non-overlapping module
spans for one prompt and 11 decode steps on rtx5090-host. Median per-step CUDA
event spans were 67.9 ms for recurrent attention, 55.4 ms for experts
and routing, 34.2 ms for indexed attention and 33.3 ms for mixers.
These spans include GPU idle time between Python submissions. The profile
cannot assign all of that time to kernel execution.

[ReplayStage](replay.py) keeps prompt execution eager and captures the
one-token work with fixed input addresses. Recurrent state is copied
from each new prompt after graph warmup and before the first replay.
The actual temporal KV dimension, attention reduction order and token
positions stay dynamic. The n-gram lookup, residual handoff, variable
attention and output checks run outside the graphs. The checkpoint's
indexer budget is 2,048. Every admitted causal key fits within that budget,
so ranking them cannot exclude a key. The runner preserves the causal
mask and rejects larger contexts. Do not extend that limit without
restoring sparse selection and testing its cache transitions.

The comparison measures both changes together. It does not isolate how
much speed came from graph replay versus avoiding redundant indexing.
The original eager path is intact. No Hyperflare serving contract, Spark
deployment or gpu-server service was changed.

## Reproduce

Use the [full-model setup](../README.md) first on a fresh installation.
The replay scripts require no additional packages in the existing lab.
The commands below assume the working directory is `mesh-link/qwen4/full`.
Use fresh output names. Run timing trials sequentially with both cards idle.

```powershell
python -B -m speed.deploy
python -B -m speed.bench replay split new-replay-split.json
python -B -m speed.bench eager split new-eager-split.json
python -B -m speed.bench replay single new-replay-single.json
python -B -m speed.bench eager single new-eager-single.json
python -B -m unittest speed.test_replay -v
```

[Split eager](eager-split.json) · [Split replay](replay-split.json) ·
[Single eager](eager-single.json) · [Single replay](replay-single.json) ·
[Streaming check](session-verified.json)

The tests audit saved reports, source hashes and exact comparisons.
The benchmark commands exercise the actual GPUs. The two-host test
uses one direction on one lab network. Other cards, arbitrary context
lengths, concurrency and throughput with multiple simultaneous users
are outside this evidence.
