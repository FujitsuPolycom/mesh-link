"""Prepare the standard linear, repeated-anchor and shared-anchor verifier graphs together."""

from contextlib import ExitStack
from b12x.preparation import PreparationSession
from ignition.preparation.scratch import ScratchArena
from depths import prepare, capture
from target import D, log


def benchmark(w, tables, pool, rt, coord, rank):
    with ExitStack() as stack:
        sess = stack.enter_context(PreparationSession(device=D, autotune=False))
        arena = ScratchArena(D, overlap=False)
        prepared = {}
        for key in ("shared", False, True):
            log("prepare", key)
            prepared[key] = prepare(
                stack, w, tables, pool, rt, coord, 8, sess, arena, branches=key
            )
        arena.finalize()
        sess.freeze()
        graphs = {key: capture(p, rt, pool, 8) for key, p in prepared.items()}
        from compact_trial import execute

        execute(graphs, pool, rank, rt)
