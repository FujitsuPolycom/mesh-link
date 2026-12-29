"""One anchor across three causal paths, using only existing model operators."""

from dataclasses import replace

import torch
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.deepseek41.attention import (
    AttentionIndices,
    PreparedGlobalKV,
)
from hyperflare_recipes.recipes.deepseek41.decoder import Scratch
from target import D

# Main graph: R A1 A2 A3 B1 B2 C1 C2. Only the compression stage needs
# per-path copies of R for pair formation, RoPE and branch-local page writes.
EXPAND = (0, 1, 2, 3, 0, 4, 5, 0, 6, 7)
SHRINK = (0, 1, 2, 3, 5, 6, 8, 9)


def set_shared(m, pos, paths):
    a, b, c = paths
    assert len(a) == 4 and len(b) == len(c) == 3 and a[0] == b[0] == c[0]

    def t(data):
        return torch.tensor(data, device=D)

    replace(m, sample_indices=m.sample_indices[:6]).set(
        t([pos, pos + 1, pos + 1]),
        t([4, 2, 2]).int(),
        t([1, 2, 3]),
        torch.arange(12, device=D, dtype=torch.int32).view(3, 4),
        t([a, b[1:] + [0, 0], c[1:] + [0, 0]]),
        t([3]).int(),
    )
    m.sample_indices.copy_(torch.arange(8, device=D))


class SharedWindow(AttentionIndices):
    def __init__(self, base, wide, extra, expand):
        self.base = base
        self.wide = wide
        self.extra = extra
        self.expand = expand

    def __call__(self, m, **kw):
        # Capture these writes once per step before any source projection.
        self.wide.starts.copy_(m.starts[:1].expand(3))
        self.wide.positions.copy_(m.positions.index_select(0, self.expand))
        self.geometry = self.extra(self.wide)
        g = self.base(m, **kw)
        # In the two suffix paths the anchor occupies the last history index.
        # Redirect that address to the main path's first staged record instead.
        path = m.requests[:, None]
        old = path * g.window_page_size + (m.starts[0] % 128)
        index = torch.where(
            (path > 0) & (g.window_indices == old), 128, g.window_indices
        )
        return replace(g, window_indices=index)


class PerPathKV:
    def __init__(self, op, shared, shrink):
        self.op = op
        self.compressor = op.compressor
        self.shared = shared
        self.shrink = shrink

    def __call__(self, source, indexer, metadata, geometry, *, gates=None, angles=None):
        if gates is not None:
            raise RuntimeError("side projection not supported in lab")
        ctx = self.shared
        expanded = source.index_select(0, ctx.expand)
        wide_angles = angles.index_select(0, ctx.expand) if angles is not None else None
        values, gate = self.op(
            expanded,
            indexer,
            ctx.wide,
            ctx.geometry.compressed(self.op.ratio),
            angles=wide_angles,
        )
        return values.index_select(
            0, self.shrink
        ), None if gate is None else gate.index_select(0, self.shrink)


def install(dec, w, pool, rt, coord, session, arena):
    wide = Metadata.allocate(10, 3, 4, D, samples=3, max_query_tokens=4)

    def t(data):
        return torch.tensor(data, device=D)

    wide.set(
        t([0, 0, 0]),
        t([4, 3, 3]).int(),
        t([1, 2, 3]),
        torch.arange(12, device=D, dtype=torch.int32).view(3, 4),
        torch.zeros((3, 4), device=D, dtype=torch.int64),
        t([3]).int(),
    )
    extra = AttentionIndices(
        wide, mode="verify", tokens=10, page_size=132, width=128, ratios=(1, 2)
    )
    shared = SharedWindow(dec.window_metadata, wide, extra, t(EXPAND))
    shrink = t(SHRINK)
    scratch = Scratch.allocate(10, 10, 3, D, engram_full_projection=False)
    source = torch.zeros((10, 5120), device=D, dtype=torch.bfloat16)
    changed = []
    for i, layer in enumerate(dec.layers):
        attn = layer.attention
        if attn.global_kv is None:
            continue
        if attn.split_swa_h24:
            raise RuntimeError("requires full SWA staging")
        op = PreparedGlobalKV(
            i,
            w.layers[i].attention,
            source,
            scratch.attention,
            wide,
            pool,
            dec.rotary,
            session=session,
            name=f"shared.kv{i}",
            indices=extra,
            deferred=True,
            runtime=rt,
            coordinator=coord,
            workspace=arena,
        )
        attn.global_kv = PerPathKV(op, shared, shrink)
        changed.append(i)
    assert changed == [2, 8, 14, 20], changed
    extra.functional()
    dec.window_metadata = shared
    return dec
