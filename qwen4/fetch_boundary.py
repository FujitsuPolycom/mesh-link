"""Read only the two neighboring Qwen4 mixers and routing weights."""

import hashlib
import json
from pathlib import Path
import requests
from safetensors.torch import save_file
import torch

REV = "79ff2f57e1debb9133b79db88fccacb63019268c"
BASE = f"https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4/resolve/{REV}/"
ROOT = Path(__file__).resolve().parent / "cache"


def read_range(name, start, end):
    r = requests.get(
        BASE + name, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=60
    )
    r.raise_for_status()
    if (
        r.status_code != 206
        or len(r.content) != end - start
        or not r.headers["Content-Range"].startswith(f"bytes {start}-{end - 1}/")
    ):
        raise RuntimeError("unexpected range response")
    return r.content


def main():
    ROOT.mkdir(exist_ok=True)
    prefix = "model.language_model.layers.20."
    shard = "model-00008-of-00009.safetensors"
    size = int.from_bytes(read_range(shard, 0, 8), "little")
    if not 0 < size < 8 << 20:
        raise ValueError("invalid header")
    h = json.loads(read_range(shard, 8, 8 + size))
    tensors = {}
    metadata = {}
    for name, v in h.items():
        if not name.startswith(prefix):
            continue
        short = name[len(prefix) :]
        if not short.startswith(
            ("attn_hyper_connection.", "mlp_hyper_connection.", "mlp.gate.")
        ):
            continue
        a, b = v["data_offsets"]
        raw = read_range(shard, 8 + size + a, 8 + size + b)
        dtype = {"F32": torch.float32, "BF16": torch.bfloat16}[v["dtype"]]
        tensors[short] = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(
            v["shape"]
        )
        metadata[short] = dict(v, sha256=hashlib.sha256(raw).hexdigest())
    if len(tensors) != 9:
        raise ValueError("missing layer 20 weights")
    save_file(tensors, ROOT / "layer20.safetensors", metadata={"source": BASE + shard})
    (ROOT / "tensors.json").write_text(
        json.dumps(dict(source=BASE + shard, tensors=metadata), indent=2)
    )
    print(len(tensors), "tensors", sum(t.nbytes for t in tensors.values()), "bytes")


if __name__ == "__main__":
    main()
