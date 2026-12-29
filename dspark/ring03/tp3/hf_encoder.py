"""Check encoder-only prefill independently of the drafter and sampling."""

from dataclasses import replace
import torch


def compare_state(full, encoder, pool, prompt):
    snapshots = []
    for graph in (full, replace(full, encoder=encoder)):
        pool.clear_for_preparation()
        logits, feedback = graph.run(prompt, draft=True)
        offset, kv = feedback.finish(graph.project)
        checks = graph.replay.finish(len(prompt))
        assert checks["score_changes"] == checks["invalid"] == 0
        assert offset == max(len(prompt) - 128, 0)
        pages = (len(prompt) + 127) // 128
        tensors = {
            "logits": logits,
            "feedback": feedback.rows,
            "projected": kv,
            "state": pool.backing[1],
            **{name: x[:pages] for name, x in pool.pages.items()},
        }
        snapshots.append(
            {k: v.contiguous().view(torch.uint8).clone() for k, v in tensors.items()}
        )
    a, b = snapshots
    assert a.keys() == b.keys() and len(a) > 4
    return dict(
        bytes=sum(v.numel() for v in a.values()),
        differences={
            k: int((v != b[k]).sum()) for k, v in a.items() if not torch.equal(v, b[k])
        },
    )


def cases(stress, c):
    source = stress * 3
    return [
        ("warm", source[:97], 12),
        ("one", source[: c + 1], 12),
        ("window", source[: c + 128], 12),
        ("guard", source[: c + 256], 12),
        ("eligible", source[: c + 257], 24),
        ("multiple", source[: 2 * c + 1 if c == 512 else 1536], 24),
        ("exact", source[: 3 * c if c == 512 else 1792], 24),
        ("limit", source[:1903], 48),
        ("reset", source[:17], 12),
    ]


def order(case, capacity):
    yield capacity, "target", 0, False
    for rep in (0, 1):
        optimized_first = bool((case + rep) % 2)
        for optimized in (optimized_first, not optimized_first):
            yield capacity, "trim", rep, optimized
