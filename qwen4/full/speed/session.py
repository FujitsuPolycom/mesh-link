"""Resident two-stage replay worker with a bounded one-sequence protocol."""

from pathlib import Path
import json
import struct
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from replay import ReplayStage
from worker import Reader, check, connect, read, run


class ReplyStream:
    """Forward one sampled ID to the controller after sending it to the first stage."""

    def __init__(self, sock):
        self.sock = sock

    def recv_into(self, b):
        return self.sock.recv_into(b)

    def sendall(self, b):
        (token,) = struct.unpack("!I", b)
        self.sock.sendall(b)
        print("TOKEN", token, flush=True)


def load(role):
    if role == "first":
        from hyperflare_recipes.recipes.qwen38.geometry import adapt_qwen4_config_dict

        cfg = adapt_qwen4_config_dict(
            json.loads(Path("model/config.json").read_text())
        )["text_config"]
        return ReplayStage(
            cfg, Path("full/expert.cubin").read_bytes(), 0, 20, source=Reader("model")
        )
    cfg = json.loads(Path("../cache/config.json").read_text())["text_config"]
    cfg["model_type"] = "qwen4_exp_text"
    return ReplayStage(
        cfg, Path("../cache/expert.cubin").read_bytes(), 20, 40, stream=sys.stdin.buffer
    )


@torch.inference_mode()
def main():
    role = sys.argv[1]
    check(role in ("first", "last"), "unknown role")
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    with connect(role, int(sys.argv[2])) as sock:
        start = time.monotonic()
        model = load(role)
        sock.sendall(b"R")
        check(read(sock, 1) == b"R", "load barrier")
        # Pay compilation and initial graph capture once, before accepting prompts.
        warm = run(
            model,
            role,
            sock,
            [
                248045,
                8678,
                198,
                24342,
                286,
                4879,
                369,
                716,
                310,
                974,
                13,
                248046,
                198,
                248045,
                846,
                198,
                3710,
                369,
                279,
                6511,
                314,
                9338,
                30,
                21134,
                440,
                799,
                3299,
                13,
                248046,
                198,
                248045,
                74455,
                198,
                248068,
                248069,
            ],
            3,
        )
        check(
            len(warm["ids"]) >= 2 and bool(model.graphs),
            "warmup did not exercise decode",
        )
        print("READY", time.monotonic() - start, flush=True)
        while True:
            if role == "first":
                line = sys.stdin.readline()
                if not line:
                    sock.sendall(bytes(4))
                    break
                ids, n = json.loads(line)
                check(1 <= len(ids) and 1 <= n and len(ids) + n <= 512, "bad request")
                sock.sendall(struct.pack("!HH", len(ids), n))
                channel = sock
            else:
                # No idle timeout for a human at the prompt. A closed socket still terminates.
                sock.settimeout(None)
                size, n = struct.unpack("!HH", read(sock, 4))
                sock.settimeout(240)
                if not size and not n:
                    break
                check(1 <= size and 1 <= n and size + n <= 512, "invalid shape")
                ids = [0] * size
                channel = ReplyStream(sock)
            result = run(model, role, channel, ids, n)
            print("REPORT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
