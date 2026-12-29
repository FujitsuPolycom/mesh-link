"""CUDA replay for the fixed-shape parts of single-sequence Qwen4 decode.

Keep the exact growing KV lengths and original eager attention arithmetic.
The indexed attention budget in this checkpoint exceeds the entire admitted
context, so every causally visible key is selected.
"""

import torch
from torch import nn
from transformers import DynamicCache
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from engine import Stage, check


class VisibleKeys(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.limit = original.token_budget
        check(self.limit >= 512, "sparse selection required for this checkpoint")

    def forward(
        self, hidden_states, position_embeddings, attention_mask, past_key_values
    ):
        check(attention_mask.shape[-1] <= self.limit, "outside dense coverage")
        return (
            attention_mask
            if attention_mask.dtype == torch.bool
            else attention_mask == 0
        )


class Replay:
    """One set of fixed addresses per graph. Never shared across concurrent requests."""

    def __init__(self, fn, *args):
        self.inputs = tuple(x.clone() for x in args)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                fn(*self.inputs)
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            self.graph.capture_begin()
            try:
                self.outputs = fn(*self.inputs)
            finally:
                self.graph.capture_end()
        torch.cuda.current_stream().wait_stream(stream)

    def __call__(self, *args):
        for dst, src in zip(self.inputs, args, strict=True):
            check(
                dst.shape == src.shape and dst.dtype == src.dtype,
                "changed replay input",
            )
            dst.copy_(src)
        self.graph.replay()
        return self.outputs


def combine(residual, value, injection):
    return residual + (value.unsqueeze(-2) * injection.unsqueeze(-1)).flatten(-2)


def finish(layer, residual, block, inj):
    after = combine(residual, block, inj)
    mixed, skip, weights = layer.mlp_hyper_connection(after)
    return combine(skip, layer.mlp(mixed), weights)


class LinearReplay:
    """The graph owns private recurrent slots, seeded from each new prompt once."""

    def __init__(self, layer, cache, x, cfg):
        self.index = layer.linear_attn.layer_idx
        self.state = DynamicCache(config=cfg)
        conv = cache.get_conv_state(self.index)
        recur = cache.get_recurrent_state(self.index)
        self.state.update_conv_state(
            conv.clone(), self.index, conv_kernel_size=conv.shape[-1]
        )
        self.state.update_recurrent_state(recur.clone(), self.index)

        def fixed(x):
            mixed, skip, inj = layer.attn_hyper_connection(x)
            out = layer.linear_attn(mixed, cache_params=self.state, attention_mask=None)
            return finish(layer, skip, out, inj)

        self.graph = Replay(fixed, x)

    def start(self, cache):
        # Discard both warm-up updates and any state left by a preceding request.
        for attr in ("get_conv_state", "get_recurrent_state"):
            src = getattr(cache, attr)(self.index)
            dst = getattr(self.state, attr)(self.index)
            check(
                src.shape == dst.shape and src.dtype == dst.dtype,
                "invalid recurrent state",
            )
            dst.copy_(src)


class IndexedReplay:
    def __init__(self, layer, x, cos, sin):
        self.attn = a = layer.self_attn

        def prepare(x, cos, sin):
            z, residual, inj = layer.attn_hyper_connection(x)
            q, gate = a.q_proj(z).view(1, 1, -1, 2 * a.head_dim).chunk(2, dim=-1)
            shape = (1, 1, -1, a.head_dim)
            q = a.q_norm(q.view(shape)).transpose(1, 2)
            k = a.k_norm(a.k_proj(z).view(shape)).transpose(1, 2)
            v = a.v_proj(z).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            return q, k, v, gate.reshape(1, 1, -1), residual, inj

        def finish_attention(attended, gate, residual, inj):
            out = a.o_proj(
                attended.reshape(1, 1, -1).contiguous() * torch.sigmoid(gate)
            )
            return finish(layer, residual, out, inj)

        self.before = Replay(prepare, x, cos, sin)
        q, k, v, gate, residual, inj = self.before(x, cos, sin)
        self.after = Replay(
            finish_attention, torch.zeros_like(q.transpose(1, 2)), gate, residual, inj
        )

    def __call__(self, x, cos, sin, cache, mask):
        q, k, v, gate, residual, inj = self.before(x, cos, sin)
        # DynamicLayer can retain its first argument. Decode only runs after prefill.
        check(cache.get_seq_length(self.attn.layer_idx) > 0, "missing prompt KV")
        keys, values = cache.update(k, v, self.attn.layer_idx)
        attended, _ = eager_attention_forward(
            self.attn, q, keys, values, mask, scaling=self.attn.scaling, dropout=0.0
        )
        return self.after(attended, gate, residual, inj)


class ReplayStage(Stage):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.graphs = {}
        for layer in self.layers:
            if hasattr(layer, "self_attn"):
                layer.self_attn.indexer = VisibleKeys(layer.self_attn.indexer)

    def reset(self):
        super().reset()
        self.seed = True

    def run(self, ids=None, x=None):
        if self.seen == 0:
            return super().run(ids, x)
        check(self.seen < 512, "context full")
        if self.first == 0:
            x = torch.nn.functional.embedding(ids, self.embed).repeat(1, 1, 4)
        check(
            x.shape == (1, 1, 8192) and x.dtype == torch.bfloat16,
            "expected one BF16 decode row",
        )
        pos = torch.arange(self.seen + 1, device="cuda")
        cos, sin = (
            t[:, -1:, :] for t in self.rotary(x, pos.view(1, 1, -1).expand(3, 1, -1))
        )
        mask = torch.zeros((1, 1, 1, self.seen + 1), dtype=x.dtype, device=x.device)
        for i, layer in enumerate(self.layers):
            if hasattr(layer, "linear_attn"):
                if layer.ple is not None:
                    x = x + layer.ple(x, ids, self.cache, conv_mask=None)
                if i not in self.graphs:
                    self.graphs[i] = LinearReplay(layer, self.cache, x, self.cfg)
                item = self.graphs[i]
                if self.seed:
                    item.start(self.cache)
                x = item.graph(x)
            else:
                if i not in self.graphs:
                    self.graphs[i] = IndexedReplay(layer, x, cos, sin)
                x = self.graphs[i](x, cos, sin, self.cache, mask)
        self.seen += 1
        self.seed = False
        if self.last == 40:
            logits = self.head(self.mixer(x)).reshape(-1)
            check(torch.isfinite(logits).all().item(), "nonfinite logits")
            return logits
        return x.contiguous()

    def unpack(self, data, rows, full):
        check(not full, "replay expects a residual-only handoff")
        return super().unpack(data, rows, full)
