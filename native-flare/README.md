# Qwen4 on rtx5090-host with native Hyperflare

[Open local chat on workstation](http://127.0.0.1:8079/) or configure a Chat
Completions client with base URL `http://127.0.0.1:8079/v1`, model
`qwen4-35b-a3b`. The local gateway requires no API key. It binds IPv4
loopback, accepts same-origin browser requests, and forwards to Flare over
SSH. Avoid sharing the Windows session with other users who should not have
access. No public or LAN HTTP listener was installed.

The page streams replies, remembers the conversation in tab memory, and
supports stopping a generation, starting a fresh thread and copying text.
Reloading clears the page history. Prompt reuse can still occur in the GPU
cache. Thinking controls the model's reasoning setting. Speculation stays
configured for five drafts with either setting. A short reply or adaptive
scheduling can use fewer drafts.

## Operation

From PowerShell at the workspace root on workstation, run

```powershell
.\mesh-link\native-flare\Start-Qwen.ps1
python -B mesh-link/native-flare/serve.py check
.\mesh-link\native-flare\Stop-Qwen.ps1
```

Start reuses the running unit after verifying its exact command line.
The transient Linux service and hidden Windows gateway do not auto-start
at boot. Run Start-Qwen.ps1 after reboot. The dedicated user service is
a transient systemd unit named `mesh-qwen4-5090`, with DynamicUser and
no new privileges. The isolated publisher trust store is
`/var/lib/mesh-qwen4-5090/trust.toml`. The server binds 127.0.0.1:18079
on rtx5090-host. Node starts a loopback SSH forward on workstation port 18079 and
serves chat and a subset of Flare API paths on port 8079. The SSH client
reconnects after a dropped connection. A working preconfigured rtx5090-host SSH
alias, Node, Python and the workspace's command-db are required.

The 10-minute idle policy requests level-1 sleep. A forced [sleep/wake
test](wake.json) measured 25,236 MiB in use before sleep and 588 MiB
during sleep. The model was backed up in host RAM. The first request
woke the GPU and took 9.0 seconds end to end. A cold start with weight
verification took about 42 seconds. The gateway never forwards the
administrative sleep endpoint.

## What was measured

[Flare 0.7.7](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.7.7)
runs the publisher-prepared
[GB202 TP1 core](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-FLARE/tree/0580d86d36ef07f1feb54a348e064fa1ba627677)
on one RTX 5090. Its signed model identity is
`Qwen4-35B-A3B-W4A16-test`. The core declares a local checkpoint,
five MTP proposals, up to four simultaneous requests and a 2,048-token
prefill chunk. The [profile](profile.json) sets a 65,536-token shared KV
budget, 65,472 advertised model limit, RAM-resident auxiliary embeddings
and no host prefix offload. This build differs from the experimental
two-machine runner and uses no DFlash2. Do not infer a matched speedup
between those engines.

The [signed inspection](inspection.json) identifies the core and publisher.
[Payload hashes](files.json) cover 48 files on rtx5090-host's local NVMe array
under /var/tmp/nvme/mesh-qwen4-cli. All files passed SHA-256 checks.
Flare verified three signatures, the publisher identity and stored weight
data. The Linux amd64 release archive SHA-256 is
`7c7c167fb871d5d9b38ca0403ca40513526db21ad132f2e801ae74f2a099c844`.
The live profile is `mesh-qwen4-mtp-rtx5090-host`. Both the CLI invocation
and the registered build come from command-db. No local export was run.

Each entry below is the median of three warm, single-request trials with
different prefixes and zero cached tokens. Prompt throughput uses the
change in the server's computed-token counter divided by request prefill
seconds. That time ends at the first committed token. First-token time
includes scheduler admission. Decode uses committed tokens after the
first divided by the server's decode time. The UI shows per-request Flare
timings plus client time to first streamed text.

| Input tokens | Prefill tok/s | Server first token | Decode tok/s |
|---:|---:|---:|---:|
| 512 | 16,810 | 31 ms | 261 |
| 2,048 | 21,085 | 98 ms | 245 |
| 8,192 | 21,044 | 390 ms | 256 |
| 16,384 | 21,038 | 780 ms | 258 |
| 32,768 | 20,952 | 1.57 s | 261 |
| 61,440 | 20,711 | 2.97 s | 262 |

The length sweep used raw token prompts from synthetic expedition
journals and 128 generated tokens. Separate text chat prompts requested
512 output tokens, with reasoning off and temperature zero. Coding
decoded at 319–339 tok/s, median 329. Story writing reached 246–252
tok/s, median 252. The [main run](benchmark.json) accepted 2,288 of
3,933 draft positions. The [60 Ki-token run](long.json) contains three
additional trials after a restart. These tests measure speed, not recall.

```powershell
python -B mesh-link/native-flare/test_bench.py -v
python -B mesh-link/native-flare/bench.py repeat.json --sizes 512 2048 8192 16384 32768 61440 --reps 3
```

The first command audits stored measurements. Run the second without
other clients to isolate the counters. It refuses to mix overlapping
completed requests into a measurement.
