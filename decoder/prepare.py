"""Repack the original BF16 tensors, without arithmetic, into contiguous stage files."""

import hashlib
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
MODELS = {
    "smol": (
        "SmolLM2-135M-Instruct",
        "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
    ),
    "qwen": (
        "Qwen3-0.6B",
        "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    ),
}


def folder(name):
    return ROOT.parent / "models" / MODELS[name][0]


def pack(name):
    path = folder(name)
    cfg = json.loads((path / "config.json").read_text())
    layers = cfg["num_hidden_layers"]
    if layers != (28 if name == "qwen" else 30):
        raise ValueError("unexpected layer count")
    CACHE.mkdir(exist_ok=True)
    with (path / "model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != MODELS[name][1]:
            raise ValueError("wrong checkpoint")
        f.seek(0)
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        start = f.tell()

        def tensor(key):
            entry = header[key + ".weight"]
            if entry["dtype"] != "BF16":
                raise ValueError(key)
            a, b = entry["data_offsets"]
            f.seek(start + a)
            return f.read(b - a)

        for stage in ("first", "last"):
            with (CACHE / f"{name}.{stage}").open("wb") as out:
                if stage == "first":
                    out.write(tensor("model.embed_tokens"))
                for i in (
                    range(layers // 2)
                    if stage == "first"
                    else range(layers // 2, layers)
                ):
                    keys = [
                        "input_layernorm",
                        "self_attn.q_proj",
                        "self_attn.k_proj",
                        "self_attn.v_proj",
                    ]
                    if name == "qwen":
                        keys += ["self_attn.q_norm", "self_attn.k_norm"]
                    keys += [
                        "self_attn.o_proj",
                        "post_attention_layernorm",
                        "mlp.gate_proj",
                        "mlp.up_proj",
                        "mlp.down_proj",
                    ]
                    for k in keys:
                        out.write(tensor(f"model.layers.{i}.{k}"))
                if stage == "last":
                    out.write(tensor("model.norm"))
                    out.write(
                        tensor(
                            "lm_head"
                            if "lm_head.weight" in header
                            else "model.embed_tokens"
                        )
                    )
            print(name, stage, (CACHE / f"{name}.{stage}").stat().st_size, flush=True)


if __name__ == "__main__":
    for model in MODELS:
        pack(model)
