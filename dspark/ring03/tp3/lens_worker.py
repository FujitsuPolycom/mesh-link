"""Apply the checkpoint's frozen vocabulary head to BF16 states from rank zero."""

import json
from pathlib import Path
import socket
import sys
import time
import torch
from safetensors import safe_open
from lens_wire import (
    HEADER,
    SIZE,
    LAYERS,
    FOCUS,
    SINGLE,
    ROWS,
    HIDDEN,
    VOCAB,
    offsets,
    read,
)
from long_policy import RollingNoise


def memory():
    return {
        s.split(":")[0]: int(s.split()[1])
        for s in Path("/proc/self/status").read_text().splitlines()
        if s.startswith(("VmSwap:", "VmRSS:"))
    }


def score(x, head, noise, running=None, seen=0):
    logits = torch.mm(x, head.t(), out_dtype=torch.float32)
    noisy = logits + noise
    best, ids = noisy.topk(5, dim=-1)
    greedy = logits.argmax(-1)
    margin = best[:, 0] - best[:, 1]
    outputs = [ids.float(), greedy[:, None].float(), margin[:, None]]
    if running is not None:
        # Use only earlier anchors in this request. No sibling, later row, or
        # ground truth can affect the correction used for the current block.
        centered = noisy - running / max(1, seen)
        corrected = centered.topk(5, dim=1).indices
        outputs += [best - noisy.logsumexp(dim=1, keepdim=True), corrected.float()]
        running.add_(logits[0])
    return torch.cat(outputs, 1)


@torch.no_grad()
def main():
    focus = "--focus" in sys.argv or "--single" in sys.argv
    layers = SINGLE if "--single" in sys.argv else FOCUS if focus else LAYERS
    model = Path("model")
    filename = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]["head.weight"]
    assert filename == "model-00043-of-00048.safetensors"
    with safe_open(str(model / filename), framework="pt", device="cpu") as checkpoint:
        head = checkpoint.get_tensor("head.weight").to("cuda").contiguous()
    assert head.shape == (VOCAB, HIDDEN) and head.dtype == torch.bfloat16
    host = torch.empty((ROWS, HIDDEN), dtype=torch.bfloat16, pin_memory=True)
    data = memoryview(host.view(torch.uint8).numpy()).cast("B")
    x = torch.zeros_like(host, device="cuda")
    empty = torch.zeros((ROWS, VOCAB), device="cuda")
    sums = {i: torch.zeros(VOCAB, device="cuda") for i in layers} if focus else {}
    for _ in range(3):
        score(x, head, empty, sums.get(layers[0]))
    torch.cuda.synchronize()
    journal = []
    stream = None
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("192.0.2.10", 29858))
        listener.listen(1)
        listener.settimeout(900)
        print("READY frozen head", tuple(head.shape), memory(), flush=True)
        conn, addr = listener.accept()
    try:
        with conn:
            if addr[0] != "192.0.2.12":
                raise ValueError("unexpected sender")
            conn.settimeout(300)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while True:
                seq, seed, pos, *lengths = HEADER.unpack(read(conn, HEADER.size))
                if not seq:
                    break
                if seq != len(journal) + 1 or pos >= 2048:
                    raise ValueError("invalid layer readout sequence")
                idx = offsets(lengths)
                if seed:
                    if stream is not None:
                        stream.close()
                    stream = RollingNoise(seed, "cuda", device_prefetch=True)
                    seen = 0
                    for buf in sums.values():
                        buf.zero_()
                if stream is None:
                    raise ValueError("no seed for initial frame")
                indices = torch.tensor(idx + [0] * (ROWS - len(idx)), device="cuda")
                noise = stream[pos : pos + ROWS].index_select(0, indices)
                baseline = noise.argmax(-1)[: len(idx)].tolist()
                sample = dict(
                    seq=seq,
                    pos=pos,
                    seed=seed,
                    lengths=lengths,
                    noise_only=baseline,
                    readouts={},
                )
                for level in layers:
                    view = data
                    while view:
                        count = conn.recv_into(view)
                        if count == 0:
                            raise EOFError("short BF16 layer payload")
                        view = view[count:]
                    start = time.perf_counter_ns()
                    x.copy_(host, non_blocking=True)
                    scores = score(x, head, noise, sums.get(level), seen)[
                        : len(idx)
                    ].tolist()
                    result = dict(
                        seq=seq,
                        layer=level,
                        us=(time.perf_counter_ns() - start) / 1000,
                        top=[[int(v) for v in row[:5]] for row in scores],
                        greedy=[int(row[5]) for row in scores],
                        gap=[row[6] for row in scores],
                    )
                    if focus:
                        result.update(
                            logp=[row[7:12] for row in scores],
                            centered=[[int(v) for v in row[12:17]] for row in scores],
                            seen=seen,
                        )
                    if level == 40:
                        result["noise_only"] = baseline
                    raw = json.dumps(
                        result, allow_nan=False, separators=(",", ":")
                    ).encode()
                    conn.sendall(SIZE.pack(len(raw)) + raw)
                    sample["readouts"][level] = result
                journal.append(sample)
                seen += 1
                if seed or seq % 100 == 0:
                    print("scored", seq, pos, memory(), flush=True)
    finally:
        if stream is not None:
            stream.close()
        Path("lens-worker.json").write_text(json.dumps(journal))
        print("closed", len(journal), memory(), flush=True)


if __name__ == "__main__":
    main()
