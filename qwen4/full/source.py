"""Pinned checkpoint access. Preserve the expert bytes and all scale tensors."""

from pathlib import Path
import json
from safetensors import safe_open
import torch

PREFIX = "model.language_model."
FIELDS = ("weight", "weight_scale", "weight_scale_2", "input_scale")
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


class Reader:
    def __init__(self, root):
        self.root = Path(root)
        self.names = json.loads(
            (self.root / "model.safetensors.index.json").read_text()
        )["weight_map"]
        self.shards = {}

    def read(self, key):
        name = self.names[key]
        if name not in self.shards:
            self.shards[name] = safe_open(
                self.root / name, framework="pt", device="cpu"
            )
        return self.shards[name].get_tensor(key)

    def part(self, n):
        stem = PREFIX + f"layers.{n}."
        result = {
            k[len(stem) :]: self.read(k)
            for k in self.names
            if k.startswith(stem)
            and ".experts." not in k
            and ".ngram_embedding." not in k
        }
        for proj in PROJECTIONS:
            for field in FIELDS:
                path = f"mlp.experts.{{}}.{proj}.{field}"
                result[f"bank.{proj}.{field}"] = torch.stack(
                    [self.read(stem + path.format(i)) for i in range(256)]
                )
        return result

    def tail(self):
        return {
            k: self.read(k)
            for k in self.names
            if k.startswith(("lm_head.", PREFIX + "hyper_connection_mixer."))
        }
