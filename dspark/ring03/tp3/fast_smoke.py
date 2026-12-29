"""Synthetic GB10 tests of MXFP4 cutoff ties with ragged lengths and physical page permutations."""

import torch
from fast_index import canonical
from stable_index import StableIndex, choose, unpack


def fixture(page, repeat):
    d = "cuda"
    u8 = dict(device=d, dtype=torch.uint8)
    n = 8
    width = 16 * page
    a = StableIndex(d)
    lengths = torch.tensor(
        [0, 1, 511, 512, 513, 521, width - 3, width], device=d, dtype=torch.int32
    )
    p = torch.stack([torch.randperm(16, device=d, dtype=torch.int32) for _ in range(n)])
    raw = torch.randint(0, 256, (16, page * 68), **u8)
    raw[:, page * 64 :] = torch.randint(118, 130, (16, page * 4), **u8)
    q = torch.randint(0, 256, (n, 32, 64), **u8)
    scales = torch.randint(116, 130, (n, 32, 4), **u8)
    weights = torch.randn((n, 32), device=d, dtype=torch.bfloat16)
    if repeat == 0:
        weights.zero_()
    pos = a.pos[:width]
    ordered = raw.index_select(0, p.flatten())
    keys = unpack(
        ordered[:, : page * 64].reshape(n, width, 64), ordered[:, page * 64 :], a.table
    )
    terms = torch.bmm(
        unpack(q, scales, a.table), keys.transpose(1, 2)
    ).relu_() * weights.unsqueeze(2)
    total = terms[:, 0].float()
    for t in terms.unbind(1)[1:]:
        total += t
    scores = total.bfloat16().float()
    expected, _ = choose(
        scores, lengths, pos, torch.zeros((n, 512), dtype=torch.int32, device=d)
    )
    original = expected.clone()
    if repeat == 0:
        original[4:, -1] = lengths[4:] - 1
    kw = dict(
        q_mxfp4=q,
        q_scales=scales,
        query_weights=weights,
        index_k_cache=raw,
        page_table=p,
        cache_lengths=lengths,
        output_indices=original,
        candidate_indices=pos.repeat(n, 1) if repeat % 2 else None,
    )
    got, stats, actual = canonical(kw, a.table)
    live = (pos < lengths[:, None]) & (lengths[:, None] > 512)
    if not torch.equal(actual[live].float(), scores[live]):
        bad = (actual.float() != scores) & live
        print(
            page,
            repeat,
            "bad scores",
            bad.sum().item(),
            bad.nonzero()[:4].tolist(),
            actual[bad][:4].tolist(),
            scores[bad][:4].tolist(),
            "ID diffs",
            (got != expected).sum().item(),
        )
        raise AssertionError("score mismatch")
    assert torch.equal(got, expected) and stats[:, 1:3].all(), stats
    if repeat == 0:
        assert stats[:, 3].sum() == 4
        original[-1, 1] = 0
        assert canonical(kw, a.table)[1][-1, 2] == 0
    if repeat == 1:
        kw["candidate_indices"][-1, 0] = 1
        assert canonical(kw, a.table)[1][-1, 1] == 0
    return live.sum().item()


if __name__ == "__main__":
    torch.manual_seed(411)
    print(
        "score matches", sum(fixture(page, i) for page in (64, 128) for i in range(10))
    )
