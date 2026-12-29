# Native GPU handoff over TCP

## RTX 5090 results on 18 December 2026

workstation ran Windows 11 with driver 610.88 and rtx5090-host ran Debian 13
with driver 595.71. Both used GPU 0. The path used 1 GbE through
Ethernet and vmbr0/nic1. Each of [run one](verified.json) and
[run two](repeat.json) used the same executable hashes, four trials
and 750 timed samples per small size per direction per trial. Both
rejected the injected corruption. All 60,000 clean GPU exchanges
including warmups passed, plus 60,000 matched host controls.

| Sender → receiver | Bytes | Mean µs | Median µs | p95 µs | p99 µs |
|---|---:|---:|---:|---:|---:|
| rtx5090-host → workstation | 8,192 | 282.2 | 277.6 | 321.8 | 422.1 |
| workstation → rtx5090-host | 8,192 | 402.0 | 367.0 | 463.7 | 524.0 |
| rtx5090-host → workstation | 32,768 | 543.5 | 546.3 | 608.7 | 615.4 |
| workstation → rtx5090-host | 32,768 | 587.2 | 562.3 | 722.8 | 885.8 |

The rtx5090-host → workstation 8 KiB trial means ranged from 262.6 to 307.0 µs.
The reverse direction had a 10.73 ms outlier. No samples were trimmed.
The 277.8 µs budget for retaining 90% of 400 tokens/s assumes one
exchange per token and unchanged compute. The faster direction averaged
4.5 µs over budget. Four rows with three committed tokens would cost
181.2 µs per token in that direction. Neither acceptance nor model
throughput was measured. Test the four-row case with a real producer
and consumer before attributing an inference benefit.

The earlier smoke.json and workstation-rtx5090-gpu.json runs predate the
device pointer accessor and initial allocation zeroing. They are excluded
from the table. The two linked files contain the per-frame nanoseconds
and the source and executable hashes for the measured build.

## Implementation

Two NVIDIA GPUs exchange opaque activation bytes over a persistent TCP
connection. The Rust library uses the CUDA driver directly and has no crate
dependencies. Each endpoint owns a pinned host allocation, a device allocation
and a nonblocking CUDA stream. The Windows executable uses nvcuda.dll.
The Linux executable uses libcuda.so.1. No CUDA toolkit is needed at runtime.

## Transport contract

Create one `Buffers` on the transfer thread. It retains the primary context,
pushes it for the buffer lifetime and restores the previous context on drop.
Keep that context current and drop owners in reverse creation order.
Bind the producer or consumer to `Buffers::device_ptr()` or use
`host()` and `upload()` to initialize the allocation. Offsets and sizes
are in bytes. Both endpoints must agree on frame size and order.

1. Finish the producing GPU work before calling `send_frame`. It copies
   the specified range to pinned memory, fences the copy, sends all bytes,
   and waits for the expected big-endian 32-bit sequence number.
2. The peer calls `receive_frame` with the same size and sequence. It
   reads the entire frame, uploads to the destination GPU, fences the
   upload and replies. The consumer can use the range on return.
3. Finish any consumption before reusing a range. Discard the connection
   after an error. In the benchmark the four-byte reply models a token ID.
   It confirms copy completion. Bitwise validation happens separately.

This prototype assumes trusted peers, an isolated LAN and one frame in
flight. There is no encryption, automatic retry, remote GPU pointer
access, or inference scheduler. The transfer loop does no GPU allocation.
It stages through host memory on both ends. There is no GPUDirect RDMA.

## Build and run

From this directory in PowerShell on workstation, use a native Windows Rust
toolchain and Ubuntu WSL with the NVIDIA driver library exposed. Stop at
any failed build or test. Run the tests on each target.

```powershell
cargo +stable-x86_64-pc-windows-msvc build --release --offline --locked
cargo +stable-x86_64-pc-windows-msvc test --release --offline --locked
wsl.exe -d Ubuntu -e bash -lc 'export LIBRARY_PATH=/usr/lib/wsl/lib CARGO_TARGET_DIR=target-linux; ~/.cargo/bin/cargo build --release --offline --locked && ~/.cargo/bin/cargo test --release --offline --locked'
python -B run.py rtx5090-host 192.0.2.11 192.0.2.10 --out repeat.json
```

The runner accepts a configured SSH alias, local LAN IPv4 address, peer
LAN IPv4 address, a fresh output file, and optional `--local-gpu`,
`--peer-gpu`, `--count` and `--trials`. Check IPs and routes before
rerunning. It verifies the remote executable hash in a unique private
directory under /var/tmp, starts a single-use listener on the specified
peer IP for the requested local IP, then removes the temporary executable
and directory. SSH handles deployment and reports. The timed data path
uses direct LAN TCP with TCP_NODELAY. The runner needs no GPU software
in Python or Rust installation on the peer.

## Verification and timing

Each endpoint preallocates 32 MiB of pinned storage and 32 MiB of device
storage plus a host reference buffer. The synthetic raw bytes vary across
frames, trials and directions. The receiver preloads the complement of
the expected bytes on the GPU, then clears its pinned buffer before
readback. Every destination byte, including warmups, must match. The
receiver sends a separate batch verdict. Before the clean run, a one-bit
fault injected at row 4, byte 4096 must cause both endpoints to fail.
The unit tests also cover short I/O, stale and truncated acknowledgments
and all 65,536 BF16 bit patterns.

The sender times from before device download until it has checked the
four-byte reply. The host control uses the same pinned storage, TCP socket
and reply protocol with both GPU copies omitted. Reference generation,
initialization, warmup, full batch readback and bit comparison are outside
the timer. Results pool timed samples by direction, size and path. Each
trial alternates order. Large cases cap the measured bytes at 24 MiB per
batch. Raw nanoseconds, source and binary hashes, sample counts and
nearest-rank percentiles are recorded in the JSON. The maximum and p99
for 1 MiB coincide because each direction has only 96 measurements.

This measures a communication round trip with synthetic BF16 storage.
It excludes model execution, draft rejection, residuals, additional state
and GPU computation of the reply. A 4,096-wide BF16 row is 8 KiB. Four
rows take 32 KiB. Compute the exposed cost per output by dividing the
mean block time by the average number of committed tokens per exchange.
