"""Qwen4 eager text diagnostic for one sequence. No serving ABI changes."""

import hashlib
import json
import struct
import sys
import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import DynamicCache
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextConfig,
    Qwen4ExpTextModel,
    Qwen4ExpTextRotaryEmbedding,
)
from source import PREFIX
from experts import Experts, Kernels

BF = torch.bfloat16


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def unpack(stream, expected):
    def read(n):
        b = stream.read(n)
        if len(b) != n:
            raise EOFError((expected, len(b), n))
        return b

    length = struct.unpack("<I", read(4))[0]
    check(0 < length < 1 << 20, "bad manifest")
    number, fields = json.loads(read(length))
    check(number == expected, (number, expected))
    sha = hashlib.sha256()
    result = {}
    for key, name, shape, n in fields:
        check(name in ("bfloat16", "uint8", "float8_e4m3fn", "float32", "int64"), name)
        check(0 < n <= 1 << 30 and key not in result, "bad field")
        dtype = getattr(torch, name)
        check(math.prod(shape) * dtype.itemsize == n, "weight geometry")
        value = torch.empty(shape, dtype=dtype)
        dest = memoryview(value.reshape(-1).view(torch.uint8).numpy())
        while len(dest):
            count = stream.readinto(dest)
            if not count:
                raise EOFError(key)
            sha.update(dest[:count])
            dest = dest[count:]
        result[key] = value
    check(sha.digest() == read(32), f"wrong stage tensor hash at {number}")
    return result


def qdq_mx(x):
    groups = x.float().reshape(-1, x.shape[-1] // 32, 32)
    maximum = groups.abs().amax(-1, keepdim=True)
    raw = torch.where(maximum == 0, torch.ones_like(maximum), maximum / 448)
    scale = torch.exp2(raw.log2().ceil().clamp(-127, 127))
    return (
        ((groups / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale)
        .bfloat16()
        .reshape(x.shape)
    )


class MXLinear(nn.Module):
    def __init__(self, w, s):
        super().__init__()
        check(
            w.dtype == torch.float8_e4m3fn
            and s.dtype == torch.uint8
            and s.shape == (w.shape[0], w.shape[1] // 32),
            "MXFP8 shape",
        )
        self.weight = torch.empty(w.shape, dtype=BF, device="cuda")
        for start in range(0, w.shape[0], 4096):
            src = w[start : start + 4096].cuda().float()
            scale = s[start : start + 4096].cuda().float()
            val = src.view(src.shape[0], -1, 32) * torch.exp2(scale - 127).unsqueeze(-1)
            self.weight[start : start + 4096].copy_(val.view_as(src))

    def forward(self, x):
        return F.linear(qdq_mx(x), self.weight)


class Ngram(nn.Module):
    """Fetch only active PLE rows by the checkpoint's plane and row IDs."""

    def __init__(self, source):
        super().__init__()
        from hyperflare_recipes.reference.qwen38_quant import decode_nvfp4

        self.decode = decode_nvfp4
        self.weight = torch.empty(0, device="meta")
        prefix = PREFIX + "layers.1.ple.ple_embedding.ngram_embedding."
        self.global_scale = source.read(prefix + "weight_scale_2")
        self.planes = [
            (
                source.read(prefix + f"shard_{i}.weight"),
                source.read(prefix + f"shard_{i}.weight_scale").view(torch.uint8),
            )
            for i in range(128)
        ]
        check(
            all(
                p.shape == (1250028, 64) and s.shape == (1250028, 8)
                for p, s in self.planes
            ),
            "unexpected PLE geometry",
        )

    def forward(self, ids):
        rows = ids.cpu().reshape(-1).tolist()
        values = torch.empty((len(rows), 64), dtype=torch.uint8)
        scales = torch.empty((len(rows), 8), dtype=torch.uint8)
        for i, row in enumerate(rows):
            plane, offset = divmod(row, 1250028)
            check(0 <= plane < 128, "bad PLE index")
            p, s = self.planes[plane]
            values[i].copy_(p[offset])
            scales[i].copy_(s[offset])
        return (
            self.decode(values, scales.view(torch.float8_e4m3fn), self.global_scale)
            .bfloat16()
            .reshape(*ids.shape, 128)
            .to(ids.device)
        )


def bind(module, weights):
    for name, param in list(module.named_parameters()):
        if ".experts." in name or "ngram_embedding.weight" in name:
            continue
        w = weights[name]
        check(param.shape == w.shape, (name, w.shape, param.shape))
        parent, _, leaf = name.rpartition(".")
        if w.dtype == torch.float8_e4m3fn:
            parent2, _, child = parent.rpartition(".")
            check(isinstance(module.get_submodule(parent), nn.Linear), name)
            setattr(
                module.get_submodule(parent2),
                child,
                MXLinear(w, weights[name + "_scale"]),
            )
        else:
            setattr(
                module.get_submodule(parent),
                leaf,
                nn.Parameter(w.cuda(), requires_grad=False),
            )


class BoundaryMixer(nn.Module):
    """Full-state control supplies exactly one prepared mix to the real next layer."""

    def __init__(self, op):
        super().__init__()
        self.op = op
        self.pending = None

    def forward(self, residual):
        if self.pending is None:
            return self.op(residual)
        mixed, injection = self.pending
        self.pending = None
        return mixed, residual, injection


class Stage:
    def __init__(self, config, cubin, first, last, source=None, stream=None):
        check((first, last) in ((0, 20), (20, 40), (0, 40)), "wrong split")
        self.first, self.last = first, last
        self.cfg = cfg = Qwen4ExpTextConfig.from_dict(config)
        cfg._attn_implementation = "eager"
        check(
            cfg.num_hidden_layers == 40
            and cfg.ple_layer_ids == [2]
            and cfg.hc_count == 4
            and cfg.hidden_size == 2048,
            "wrong model",
        )
        with torch.device("meta"):
            tree = Qwen4ExpTextModel(cfg)
        self.rotary = Qwen4ExpTextRotaryEmbedding(cfg).cuda()
        self.kernels = Kernels(cubin)
        if first == 0:
            self.embed = source.read(PREFIX + "embed_tokens.weight").cuda()
        if last == 20:
            self.sender_mix = tree.layers[20].attn_hyper_connection.eval()
            stem = PREFIX + "layers.20.attn_hyper_connection."
            bind(
                self.sender_mix,
                {k: source.read(stem + k) for k in self.sender_mix.state_dict()},
            )
        self.layers = []
        for i in range(first, last):
            layer = tree.layers[i]
            data = source.part(i) if source else unpack(stream, i)
            layer.mlp.experts = Experts(data, self.kernels)
            if i == 1:
                ple = layer.ple.ple_embedding
                ple.ngram_embedding = Ngram(source)
                for k in (
                    "layer_multipliers",
                    "ngram_heads_vocab_sizes",
                    "ngram_heads_offsets",
                ):
                    setattr(ple, k, data["ple.ple_embedding." + k].cuda())
            bind(layer, data)
            check(
                not any(p.is_meta for p in layer.parameters()), f"meta parameters {i}"
            )
            self.layers.append(layer.eval())
            del data
            if i % 5 == 4:
                print(
                    "loaded through",
                    i,
                    "GPU MiB",
                    torch.cuda.memory_allocated() >> 20,
                    file=sys.stderr,
                    flush=True,
                )
        if last == 40:
            if first == 20:
                self.layers[0].attn_hyper_connection = BoundaryMixer(
                    self.layers[0].attn_hyper_connection
                )
            data = source.tail() if source else unpack(stream, "tail")
            self.mixer = tree.hyper_connection_mixer.eval()
            stem = PREFIX + "hyper_connection_mixer."
            bind(
                self.mixer,
                {k[len(stem) :]: v for k, v in data.items() if k.startswith(stem)},
            )
            self.head = MXLinear(data["lm_head.weight"], data["lm_head.weight_scale"])
        self.reset()
        torch.cuda.synchronize()

    def reset(self):
        self.cache = DynamicCache(config=self.cfg)
        self.seen = 0

    def pack(self, x, full):
        if not full:
            return x
        mixed, residual, injection = self.sender_mix(x)
        check(
            mixed.dtype == residual.dtype == injection.dtype == BF,
            "unexpected carry precision",
        )
        return torch.cat([residual.flatten(), mixed.flatten(), injection.flatten()])

    def unpack(self, data, rows, full):
        if full:
            residual, mixed, inj = data.split([rows * 8192, rows * 2048, rows * 4])
            self.layers[0].attn_hyper_connection.pending = (
                mixed.view(1, rows, 2048),
                inj.view(1, rows, 4),
            )
        else:
            residual = data
        return residual.view(1, rows, 8192)

    def run(self, ids=None, x=None):
        if self.first == 0:
            x = F.embedding(ids, self.embed).repeat(1, 1, 4)
        n = x.shape[1]
        check(
            x.dtype == BF and x.shape == (1, n, 8192) and self.seen + n <= 512,
            "invalid residual or length",
        )
        pos = torch.arange(self.seen + n, device="cuda")
        rotary = self.rotary(x, pos.view(1, 1, -1).expand(3, 1, -1))
        allowed = pos[None, :] <= pos[-n:, None]
        mask = torch.zeros((1, 1, n, len(pos)), device="cuda", dtype=BF).masked_fill_(
            ~allowed, torch.finfo(BF).min
        )
        for layer in self.layers:
            x = layer(
                x,
                position_embeddings=rotary,
                attention_mask=mask,
                conv_mask=None,
                past_key_values=self.cache,
                ple_input_ids=ids,
            )
        self.seen += n
        if self.last == 40:
            logits = self.head(self.mixer(x[:, -1:])).reshape(-1)
            check(torch.isfinite(logits).all().item(), "nonfinite logits")
            return logits
        return x.contiguous()
