"""TP3 lab only. Deterministic cutoff fill on top of the native MXFP4 indexer."""

import torch
import triton
import triton.language as tl

from stable_index import StableIndex, per_token_pages


@triton.jit
def _unpack(X, S, TABLE, ROWS: tl.constexpr):
    row = tl.arange(0, ROWS)[:, None]
    d = tl.arange(0, 128)[None, :]
    pair = tl.load(X + row * 64 + d // 2).to(tl.int32)
    scale = tl.load(S + row * 4 + d // 32).to(tl.int32)
    return tl.load(TABLE + scale * 512 + pair * 2 + d % 2)


@triton.jit
def _decode(
    Q,
    QS,
    CACHE,
    PAGES,
    TABLE,
    KEYS,
    QUERIES,
    PAGE: tl.constexpr,
    PS: tl.constexpr,
    CS: tl.constexpr,
    W: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    offsets = tl.arange(0, 32)[:, None] * 128 + tl.arange(0, 128)[None, :]
    if block == W // 32:
        q = _unpack(Q + row * 32 * 64, QS + row * 32 * 4, TABLE, 32)
        tl.store(QUERIES + row * 32 * 128 + offsets, q)
    else:
        first = block * 32
        page = tl.load(PAGES + row * PS + first // PAGE)
        base = CACHE + tl.maximum(page, 0) * CS
        k = _unpack(
            base + (first % PAGE) * 64, base + PAGE * 64 + (first % PAGE) * 4, TABLE, 32
        )
        tl.store(KEYS + (row * W + first) * 128 + offsets, k)


@triton.jit
def _sum_heads(DOTS, WEIGHTS, LENS, SCORES, W: tl.constexpr):
    row = tl.program_id(0)
    start = tl.program_id(1) * 64
    length = tl.load(LENS + row)
    if (length <= 512) | (start >= length):
        return
    columns = start + tl.arange(0, 64)
    # Round each product once, then add in ascending head order.
    total = tl.full((64,), 0.0, tl.float32)
    for h in tl.static_range(32):
        dots = tl.load(DOTS + (row * 32 + h) * W + columns)
        weight = tl.load(WEIGHTS + row * 32 + h).to(tl.bfloat16)
        term = (tl.maximum(dots.to(tl.float32), 0.0) * weight.to(tl.float32)).to(
            tl.bfloat16
        )
        total = total + term.to(tl.float32)
    tl.store(SCORES + row * W + columns, total.to(tl.bfloat16))


@triton.jit
def _fill(
    SCORES, LENS, ORIGINAL, OUT, CAND, STATS, W: tl.constexpr, CSTRIDE: tl.constexpr
):
    r = tl.program_id(0)
    n = tl.load(LENS + r)
    i = tl.arange(0, W)
    j = tl.arange(0, 512)
    orig = tl.load(ORIGINAL + r * 512 + j)
    valid = (n >= 0) & (n <= W)
    if CSTRIDE > 0:
        candidates = tl.load(CAND + r * CSTRIDE + i, mask=i < n, other=-1)
        valid = valid & (tl.sum(((i < n) & (candidates != i)).to(tl.int32), 0) == 0)
    tl.store(STATS + r * 4, n)
    tl.store(STATS + r * 4 + 1, valid.to(tl.int32))
    if n <= 512:
        expected = tl.where(j < n, j, -1)
        same = tl.sum((orig != expected).to(tl.int32), 0) == 0
        tl.store(OUT + r * 512 + j, expected)
        tl.store(STATS + r * 4 + 2, same.to(tl.int32))
        tl.store(STATS + r * 4 + 3, (~same).to(tl.int32))
        return
    # Validate the original order, bounds and number of strict winners.
    prev = tl.load(ORIGINAL + r * 512 + j - 1, mask=j > 0, other=-1)
    ordered = tl.sum(((orig <= prev) | (orig >= n) | (orig >= W)).to(tl.int32), 0) == 0
    row = SCORES + r * W
    chosen = tl.load(row + orig, mask=(orig >= 0) & (orig < W), other=-float("inf")).to(
        tl.float32
    )
    cut = tl.min(chosen, 0)
    scores = tl.load(row + i, mask=i < n, other=-float("inf")).to(tl.float32)
    better = (i < n) & (scores > cut)
    tied = (i < n) & (scores == cut)
    strict = tl.sum(better.to(tl.int32), 0)
    keep = better | (tied & (tl.cumsum(tied.to(tl.int32), 0) <= 512 - strict))
    dest = tl.cumsum(keep.to(tl.int32), 0) - 1
    ok = (
        ordered
        & (strict == tl.sum((chosen > cut).to(tl.int32), 0))
        & (tl.sum(keep.to(tl.int32), 0) == 512)
    )
    prev_id = tl.load(
        ORIGINAL + r * 512 + dest, mask=keep & (dest >= 0) & (dest < 512), other=-1
    )
    changed = tl.sum((keep & (prev_id != i)).to(tl.int32), 0) > 0
    tl.store(OUT + r * 512 + dest, i, mask=keep & (dest >= 0) & (dest < 512))
    tl.store(STATS + r * 4 + 2, ok.to(tl.int32))
    tl.store(STATS + r * 4 + 3, changed.to(tl.int32))


def canonical(kw, table):
    q, s, w, c, n, out = (
        kw[k]
        for k in (
            "q_mxfp4",
            "q_scales",
            "query_weights",
            "index_k_cache",
            "cache_lengths",
            "output_indices",
        )
    )
    candidates = kw["candidate_indices"]
    rows = len(q)
    assert (
        q.shape == (rows, 32, 64)
        and s.shape == (rows, 32, 4)
        and w.numel() == rows * 32
    )
    p = per_token_pages(kw, rows)
    assert out.shape == (rows, 512) and c.ndim == 2 and c.stride(1) == 1
    assert all(t.is_contiguous() for t in (q, s, w, n, out))
    assert c.shape[1] in (64 * 68, 128 * 68)
    page = c.shape[1] // 68
    width = 16 * page
    assert candidates is None or (
        candidates.shape[1] >= width and candidates.stride(1) == 1
    )
    scores = torch.empty((rows, width), dtype=torch.bfloat16, device=q.device)
    stats = torch.empty((rows, 4), dtype=torch.int32, device=q.device)
    selected = torch.empty_like(out)
    keys = torch.empty((rows, width, 128), dtype=torch.bfloat16, device=q.device)
    queries = torch.empty((rows, 32, 128), dtype=torch.bfloat16, device=q.device)
    _decode[(rows, width // 32 + 1)](
        q, s, c, p, table, keys, queries, page, p.stride(0), c.stride(0), width
    )
    dots = torch.bmm(queries, keys.transpose(1, 2))
    _sum_heads[(rows, width // 64)](dots, w, n, scores, width, num_warps=2)
    _fill[(rows,)](
        scores,
        n,
        out,
        selected,
        candidates,
        stats,
        width,
        0 if candidates is None else candidates.stride(0),
    )
    return selected, stats, scores


class FastIndex(StableIndex):
    def __init__(self, device, *, crosscheck=False):
        super().__init__(device)
        self.crosscheck = crosscheck

    def resolve(self, kw):
        selected, stats, _ = canonical(kw, self.table)
        original = kw["output_indices"]
        if self.crosscheck:
            super().resolve(kw)
            reference = self.samples.pop()
            stats[:, 2] &= (original == selected).all(1).int() & (
                stats == reference
            ).all(1).int()
        self.samples.append(stats)
        original.copy_(selected)
