"""Lab-only, bounded MXFP4 selection reference for an eight-row CUDA graph.

Run the original selector, compare the chosen score multiset against a dense
reference, and resolve equal-score ties by increasing logical position.
"""

from contextlib import contextmanager

import torch


def values(device):
    # Look up a pair of E2M1 values by (UE8M0 scale byte, packed pair).
    v = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=device)
    v = torch.cat((v, -v))
    byte = torch.arange(256, device=device)
    pairs = torch.stack((v[byte % 16], v[byte // 16]), dim=1)
    return (
        (torch.exp2(byte.float() - 127)[:, None, None] * pairs)
        .to(torch.bfloat16)
        .view(-1, 2)
    )


def unpack(packed, scales, table):
    indices = packed.reshape(-1, 4, 16).int() + (scales.reshape(-1, 4, 1).int() << 8)
    return table.index_select(0, indices.flatten()).reshape(*packed.shape[:-1], 128)


def choose(scores, lengths, positions, original):
    width = scores.shape[1]
    masked = scores.masked_fill(positions >= lengths[:, None], float("-inf"))
    order = masked.argsort(dim=1, descending=True, stable=True)[:, :512].int()
    order = torch.where(positions[:512] < lengths[:, None], order, width)
    selected = order.sort(dim=1).values
    selected = torch.where(selected == width, -1, selected)

    # A canonical choice is permitted to change ties only. Measure all rows.
    def taken(ids):
        x = scores.gather(1, ids.clamp(0, width - 1).long())
        return x.masked_fill(ids < 0, float("-inf")).sort(dim=1).values

    equal = (taken(original) == taken(selected)).all(1)
    return selected, equal


def per_token_pages(kw, rows):
    """Expand the multiquery selector's branch IDs for the dense score check."""
    pages, requests = kw["page_table"], kw.get("request_ids")
    if kw.get("query_start_loc") is not None:
        raise ValueError("the lab expects explicit request ids or per-token pages")
    if requests is not None:
        if requests.shape != (rows,) or requests.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(
                f"invalid selector request ids {requests.shape}, {requests.dtype}"
            )
        pages = pages.index_select(0, requests)
    if pages.shape != (rows, 16) or pages.stride(1) != 1:
        raise ValueError(
            f"invalid selector page table {pages.shape} for {rows} token rows"
        )
    return pages


class StableIndex:
    def __init__(self, device):
        self.table = values(device)
        self.pos = torch.arange(2048, dtype=torch.int32, device=device)
        self.samples = []

    def resolve(self, kw):
        packed = kw["q_mxfp4"]
        cache = kw["index_k_cache"]
        lengths = kw["cache_lengths"]
        original = kw["output_indices"]
        n = packed.shape[0]
        pages = per_token_pages(kw, n)
        size = cache.shape[1] // 68
        assert size in (64, 128) and cache.shape[1] == size * 68, cache.shape
        width = 16 * size
        if packed.shape != (n, 32, 64):
            raise ValueError(packed.shape)
        raw = cache.index_select(0, pages.flatten().clamp_min(0))
        keys = unpack(
            raw[:, : size * 64].reshape(n, width, 64), raw[:, size * 64 :], self.table
        )
        queries = unpack(packed, kw["q_scales"], self.table)
        dots = torch.bmm(queries, keys.transpose(1, 2)).relu_()
        terms = dots * kw["query_weights"].view(n, 32, 1).bfloat16()
        total = terms[:, 0].float()
        for term in terms.unbind(1)[1:]:
            total.add_(term)
        scores = total.bfloat16().float()
        positions = self.pos[:width]
        selected, equal = choose(scores, lengths, positions, original)
        valid = (lengths <= width) & (lengths >= 0)
        # At <=2048 positions the candidate producer publishes all blocks.
        if kw["candidate_indices"] is not None:
            candidates = kw["candidate_indices"][:, :width]
            valid &= ((positions >= lengths[:, None]) | (candidates == positions)).all(
                1
            )
        changed = (selected != original).any(1)
        self.samples.append(
            torch.stack((lengths, valid.int(), equal.int(), changed.int()), 1)
        )
        original.copy_(selected)

    @contextmanager
    def install(self):
        # Scope the wrapper to capture in a single isolated Python process.
        from hyperflare_recipes.components import mxfp4_indexer as index
        from b12x.attention import dsa_indexer as dsa

        bind, run = index._bind_mxfp4_plan, dsa.run
        pending = {}

        def watch(plan, **kwargs):
            b = bind(plan, **kwargs)
            pending[id(b)] = kwargs
            return b

        def check(b):
            result = run(b)
            kw = pending.pop(id(b), None)
            if kw is not None:
                self.resolve(kw)
            return result

        index._bind_mxfp4_plan, dsa.run = watch, check
        try:
            yield
        finally:
            index._bind_mxfp4_plan, dsa.run = bind, run

    def status(self):
        # Two warmups precede capture. The final eight select operations
        # correspond to the eight index source layers in the recorded graph.
        assert len(self.samples) >= 8, len(self.samples)
        rows = torch.cat(self.samples[-8:])
        return [
            int(x)
            for x in torch.stack(
                (
                    (rows[:, 0] > 0).sum(),
                    (rows[:, 1] == 0).sum(),
                    (rows[:, 2] == 0).sum(),
                    rows[:, 3].sum(),
                )
            ).tolist()
        ]
