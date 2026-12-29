"""Consume full or reconstructed Qwen4 carries on rtx5090-host before replying to workstation."""

import json
import math
from pathlib import Path
import socket
import struct
import sys

import torch
from safetensors.torch import load_file
from probe import BF, DEV, build_ops, capture, require, mismatch
from measure import MATRIX


def read(sock, view):
    while view:
        n = sock.recv_into(view)
        if n == 0:
            raise EOFError("truncated frame")
        view = view[n:]


def run_shape(sock, weights, rows, count, sequence):
    kind, specs, inputs, producer, rebuild, consume = build_ops(weights, rows)
    lengths = [math.prod(s.shape) for s in specs]
    full = sum(lengths)
    host = torch.empty(full, dtype=BF, pin_memory=True)
    buf = torch.empty(full, dtype=BF, device=DEV)

    def unpack(x):
        return tuple(
            v.view(spec.shape) for v, spec in zip(x.split(lengths), specs, strict=True)
        )

    def process(carry):
        return (*carry, *consume(carry))

    def run_full():
        return process(unpack(buf))

    def run_small():
        return process(rebuild(buf[: lengths[0]].view(specs[0].shape)))

    refs = []
    for seed in (41, 92, 165):
        raw = bytearray(Path(f"frames/{rows}-{seed}.bf16").read_bytes())
        require(len(raw) == 2 * full, "bad peer fixture")
        buf.copy_(torch.frombuffer(raw, dtype=BF))
        refs.append(tuple(x.clone() for x in run_full()))
    # Output storage is private to the receiver. No sender scratch is shared.
    graphs = {False: capture(run_full), True: capture(run_small)}
    warm = max(1, count // 10)
    total = count + warm
    saved = [torch.empty((total, *x.shape), dtype=x.dtype, device=DEV) for x in refs[0]]
    stream = torch.cuda.current_stream()
    for trial in range(4):
        for compact in (trial % 2 == 1, trial % 2 == 0):
            n = lengths[0] if compact else full
            src = host[:n]
            dst = buf[:n]
            raw = memoryview(src.view(torch.uint8).numpy())
            graph, outputs = graphs[compact]
            buf.fill_(float("nan"))
            for x in saved:
                x.fill_(float("nan"))
            stream.synchronize()
            sock.sendall(b"R")
            require(sock.recv(1) == b"R", "missing ready marker")
            for i in range(total):
                sequence += 1
                read(sock, raw)
                dst.copy_(src, non_blocking=True)
                graph.replay()
                # Both modes retain the same tensors for full, untimed verification.
                for x, y in zip(saved, outputs, strict=True):
                    x[i].copy_(y)
                stream.synchronize()
                sock.sendall(struct.pack("!I", sequence))
            for j in range(3):
                for got, expected in zip(saved, refs[(j + trial) % 3], strict=True):
                    target = got[j::3]
                    require(
                        mismatch(target, expected.expand_as(target)) == 0,
                        f"bad result {rows=} {trial=} {j=} {compact=}",
                    )
            sock.sendall(b"V")
    return sequence


def main():
    bind, allowed = sys.argv[1:3]
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        weights = load_file("layer20.safetensors", device="cuda:0")
        with socket.socket() as listener:
            listener.settimeout(25)
            listener.bind((bind, 0))
            listener.listen(1)
            print("PORT", listener.getsockname()[1], flush=True)
            conn, addr = listener.accept()
        with conn:
            require(addr[0] == allowed, "unexpected source")
            conn.settimeout(25)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            seq = 0
            for rows, count in MATRIX.items():
                seq = run_shape(conn, weights, rows, count, seq)
            print(
                json.dumps({"verified": seq, "device": torch.cuda.get_device_name(0)})
            )


if __name__ == "__main__":
    main()
