"""Qwen4 text workers. Only the final worker creates logits or chooses tokens."""

import contextlib
import hashlib
import json
import socket
import struct
import sys
import time
from pathlib import Path

import torch
from engine import Stage, check
from source import Reader

EOS = (248046, 248044)
SERVER = "192.0.2.10"
CLIENT = "192.0.2.11"


def read(sock, n):
    data = bytearray(n)
    view = memoryview(data)
    while view:
        got = sock.recv_into(view)
        if not got:
            raise EOFError("peer closed before end of frame")
        view = view[got:]
    return data


def connect(role, port):
    if role == "first":
        with socket.socket() as listener:
            listener.bind((SERVER, 0))
            listener.listen(1)
            listener.settimeout(240)
            print(f"PORT {listener.getsockname()[1]}", flush=True)
            sock, address = listener.accept()
        check(address[0] == CLIENT, f"unexpected client address {address[0]}")
    else:
        sock = socket.create_connection((SERVER, port), timeout=30)
    sock.settimeout(240)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock


def run(model, role, sock, ids, limit, full=False):
    check(
        0 < len(ids)
        and 1 <= limit
        and len(ids) + limit <= 512
        and all(0 <= i < 248320 for i in ids),
        "bad input",
    )
    model.reset()
    row_bytes = 20488 if full else 16384
    output = []
    scores = hashlib.sha256()
    boundary = hashlib.sha256()
    steps = []
    torch.cuda.synchronize()
    begin = time.monotonic_ns()
    for i in range(limit):
        rows = len(ids) if i == 0 else 1
        if role == "last":
            raw = read(sock, rows * row_bytes)
            boundary.update(raw)
            x = model.unpack(
                torch.frombuffer(raw, dtype=torch.bfloat16).cuda(), rows, full
            )
            val = model.run(x=x)
            check(model.layers[0].attn_hyper_connection.pending is None, "unused carry")
        else:
            batch = ids if not i else [output[-1]]
            val = model.run(ids=torch.tensor([batch], dtype=torch.long, device="cuda"))
        if role == "first":
            raw = memoryview(
                model.pack(val, full).view(torch.uint8).cpu().numpy().reshape(-1)
            )
            check(len(raw) == rows * row_bytes, "unexpected carry")
            boundary.update(raw)
            sock.sendall(raw)
            token = struct.unpack("!I", read(sock, 4))[0]
        else:
            token = val.argmax().item()
            scores.update(val.view(torch.uint8).cpu().numpy().tobytes())
            if role == "last":
                sock.sendall(struct.pack("!I", token))
        check(0 <= token < 248320, "invalid token")
        output.append(token)
        steps.append(time.monotonic_ns() - begin)
        if token in EOS:
            break
    return dict(
        ids=output,
        first_ms=steps[0] / 1e6,
        elapsed_ns=steps,
        tps=(len(steps) - 1) * 1e9 / (steps[-1] - steps[0]) if len(steps) > 1 else None,
        logits_sha256=scores.hexdigest() if role != "first" else None,
        boundary_sha256=boundary.hexdigest() if sock else None,
        activation_bytes=(len(ids) + len(output) - 1) * row_bytes if sock else 0,
        mode=("full" if full else "residual") if sock else "single",
    )


@torch.inference_mode()
def main():
    role, port = sys.argv[1], int(sys.argv[2])
    check(role in ("first", "last", "single"), "role")
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    if role == "last":
        config = json.loads(Path("../cache/config.json").read_text())["text_config"]
        config["model_type"] = "qwen4_exp_text"
        cubin = Path("../cache/expert.cubin").read_bytes()
        source = None
        first, last = 20, 40
        stream = sys.stdin.buffer
    else:
        from hyperflare_recipes.recipes.qwen38.geometry import adapt_qwen4_config_dict

        config = adapt_qwen4_config_dict(
            json.loads(Path("model/config.json").read_text())
        )["text_config"]
        cubin = Path("full/expert.cubin").read_bytes()
        source = Reader("model")
        first, last = 0, 20 if role == "first" else 40
        stream = None
    # The receiver holds no prompt text. The small header sends only token counts.
    with connect(role, port) if role != "single" else contextlib.nullcontext() as sock:
        if role != "last":
            tasks = json.loads(sys.stdin.readline())
            if role == "first":
                header = json.dumps(
                    [(len(x), n, mode) for x, n, mode in tasks]
                ).encode()
                sock.sendall(struct.pack("!I", len(header)) + header)
        else:
            length = struct.unpack("!I", read(sock, 4))[0]
            check(0 < length <= 65536, "invalid header")
            shapes = json.loads(read(sock, length))
            check(
                all(
                    0 < r <= 512 and 0 < n <= 512 and isinstance(mode, bool)
                    for r, n, mode in shapes
                ),
                "bad task",
            )
            tasks = [([0] * r, n, mode) for r, n, mode in shapes]
        load = time.monotonic()
        model = Stage(config, cubin, first, last, source=source, stream=stream)
        load = time.monotonic() - load
        if sock:
            sock.sendall(b"R")
            check(read(sock, 1) == b"R", "synchronization failed")
        report = dict(
            role=role,
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            layers=[first, last],
            load_seconds=load,
            weights_cuda=torch.cuda.memory_allocated(),
            results=[],
        )
        for ids, limit, *mode in tasks:
            result = run(model, role, sock, ids, limit, mode[0] if mode else False)
            report["results"].append(result)
            print(
                role,
                "tokens",
                len(result["ids"]),
                "decode",
                result["tps"],
                file=sys.stderr,
                flush=True,
            )
        report["peak_cuda"] = torch.cuda.max_memory_allocated()
        print("REPORT " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
