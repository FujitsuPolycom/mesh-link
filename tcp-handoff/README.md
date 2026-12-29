# One pipeline boundary on 1 GbE

The first decision is whether to test one token or a block of tokens across
two hosts. On this link, try **four BF16 rows in a single exchange** first.
The two directions took 537 and 574 µs on average for four rows. A four-row
round that commits three output tokens would spend 179–191 µs per token on
host communication. That leaves 86–99 µs per token for other exposed costs
under a 400 tok/s baseline and a 90% retention target. Actual acceptance,
GPU costs and available overlap remain unmeasured.

## Measurements

The Windows workstation and Linux host `gpu-server` each reported 1,000 Mb/s
full duplex and MTU 1500 on the LAN path (Ethernet and nic0 via vmbr0).
The test ran on 2026-12-18. The SSH session started a disposable Python
worker and collected its results. Data traveled over a direct TCP socket
on the LAN. The worker closed its listener after one connection.
No GPU, model, RoCE or Hyperflare process was involved.

The sending host times one blocking send through receipt of a four-byte
sequence number. The receiving host compares the whole payload with an
independently generated reference before replying. Each payload is a
distinct synthetic byte string, preserving arbitrary BF16 bit patterns.
The test does not sample a model or read real activations. Both directions
use TCP_NODELAY with one exchange in flight. The timer includes Python,
TCP, host scheduling, verification, the network and the small reply.
These are round trips, so do not halve them or charge a full reply for
each stage of a longer pipeline.

Three trials per direction alternated order and excluded warmup samples.
All 42,828 exchanges including warmups and controls passed byte checks.
The table pools samples by direction. All latencies are in microseconds.

| Sender | Bytes | Samples | p50 | p95 | p99 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Workstation | 4 | 6,000 | 228.1 | 241.5 | 253.9 | 229.0 |
| gpu-server | 4 | 6,000 | 227.4 | 240.4 | 251.5 | 229.1 |
| Workstation | 8,192 | 6,000 | 367.9 | 397.2 | 417.3 | 373.4 |
| gpu-server | 8,192 | 6,000 | 327.9 | 354.9 | 386.0 | 330.5 |
| Workstation | 32,768 | 2,304 | 574.0 | 594.7 | 606.4 | 574.2 |
| gpu-server | 32,768 | 2,304 | 531.8 | 557.0 | 600.3 | 537.4 |

The primary data in [blocks.json](../blocks.json) also covers 16 KiB,
64 KiB and 1 MiB. The exploratory files `smoke.json` and
`workstation-gpu-server.json` used a runner without the 32 KiB case.
The analysis checks the exact runner hash for the primary data.

## Reproduce

Use Python 3.10 or later, OpenSSH with an existing peer alias, and
a trusted private LAN permitting direct TCP connections. The Linux peer
needs Python 3 and a reachable IPv4 address. The runner sends no model
data. Choose a fresh output path. From this directory, run

```sh
python -B test_handoff.py -v
python -B analyze.py blocks.json --rate 400 --retain 0.9
python -B handoff.py run PEER_SSH_ALIAS LOCAL_LAN_IP PEER_LAN_IP --out new-run.json
python -B analyze.py new-run.json --rate 400 --retain 0.9
```

For baseline throughput R and retention fraction f, the additional
budget per output is `1e6 * (1/f - 1) / R` microseconds. Divide mean
round-trip time by that budget to obtain the minimum *average* committed
outputs per exchange. This assumes fixed compute per output, one
unhidden exchange, and no additional metadata or transfers. With 400
tok/s and 90% retention the budget is 277.8 µs. For four rows the
thresholds are 1.94 and 2.07 outputs per exchange. A real block verifier
also pays for rejected work, sampling, and any auxiliary state transfers.

## First integration experiment

Repeat on two Linux GPU hosts. Compare one row with four rows, holding
the production model, context and decoding policy fixed. Start from a
GPU-ready buffer, include staging and synchronization, and verify every
BF16 bit after delivery to the receiving GPU. Measure the time through
the token reply, the actual bytes on the wire, and committed output
tokens per round. Include residuals and any speculative hidden states
required by the model. Compare single-stream decode and prefill separately
against a matched fast-link run before changing Hyperflare scheduling.

## Consumer GPU hosts on 1 GbE

Each host pair ran three trials with up to 750 samples per size and
direction. All 67,644 exchanges passed exact checks, including warmups.
For the table below, the first host sent 8,192 bytes and timed the
four-byte reply. Each direction has 2,250 timed samples. The GPU names
identify hosts only. The timed path used host memory.

| Sender → receiver | Median µs | p95 µs | p99 µs | Mean µs |
|---|---:|---:|---:|---:|
| [rtx5090-host → workstation](../workstation-rtx5090.json) | 231.7 | 273.7 | 284.5 | 238.5 |
| workstation → rtx5090-host | 363.1 | 411.0 | 422.8 | 371.9 |
| [rtx4080s-host → workstation](../workstation-rtx4080s.json) | 277.1 | 358.7 | 405.7 | 277.6 |
| workstation → rtx4080s-host | 280.5 | 419.6 | 464.7 | 307.7 |
| [rtx5090-host → rtx4080s-host](../rtx5090-rtx4080s.json) | 184.4 | 368.0 | 511.9 | 215.7 |
| rtx4080s-host → rtx5090-host | 355.9 | 547.3 | 562.8 | 340.1 |

Try rtx5090-host → workstation first. Both hosts have RTX 5090 GPUs and this
direction had the lowest p99. On rtx5090-host, vmbr0 uses the 1 GbE nic1.
The separate 10 GbE interface did not carry benchmark payloads.

For workstation, run `handoff.py run` with `--count 750 --repeats 3`.
For two remote Linux hosts, the coordinator starts both endpoints via
SSH and keeps the benchmark traffic between their LAN addresses.
In this invocation, `local` in the results refers to rtx5090-host.

```sh
python -B pair.py rtx5090-host RTX5090_HOST_LAN_IP rtx4080s-host RTX4080S_HOST_LAN_IP --out linux-run.json
python -B analyze.py linux-run.json
```
