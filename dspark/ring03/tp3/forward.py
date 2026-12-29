"""An eager Hyperflare verification block, outside scheduler capture."""

import torch
import torch.distributed as dist
from b12x.preparation import PreparationSession
from ignition.preparation.scratch import ScratchArena
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoder, Scratch
from target import D, W, log


def setmeta(m, start, ids):
    def t(x):
        return torch.tensor([x], device=D)

    width = m.token_ids.numel()
    if not 1 <= len(ids) <= width:
        raise ValueError("invalid live row count")
    m.set(
        t(start),
        t(len(ids)).int(),
        t(1),  # State row zero is reserved for inactive requests.
        torch.arange(m.page_table.shape[1], device=D, dtype=torch.int32).view(1, -1),
        t(ids + [0] * (width - len(ids))),
        t(1).int(),
    )


def execute(w, tables, disk, rt, coord, rank, mode):
    import ignition.components.roce
    from b12x.comm import roce
    from hyperflare_recipes.components import collectives

    ignition.components.roce = roce
    assert collectives._roce(rt), type(rt)
    from hf_requests import COMPARISONS, ENCODER_TRIALS

    if mode in (
        "recipe",
        "recipecheck",
        "recipeprompt",
        "recipewide",
        *COMPARISONS,
        *ENCODER_TRIALS,
        "recipedraft",
        "recipehorizon",
        "recipeshape",
        "recipeearly",
        "recipelens",
        "recipefocus",
        "recipelate",
        "recipeapi",
    ):
        from hf_trial import benchmark as integrated

        return integrated(
            w,
            tables,
            rt,
            coord,
            rank,
            check_only=mode == "recipecheck",
            api=mode == "recipeapi",
            custom=mode == "recipeprompt",
            wide=mode in ("recipewide", "recipedraft", *COMPARISONS, *ENCODER_TRIALS),
            draft_test=mode == "recipedraft",
            horizon=mode in ("recipehorizon", "recipeshape", "recipeearly"),
            early=mode == "recipeearly",
            lens=mode in ("recipelens", "recipefocus", "recipelate"),
            focus="single" if mode == "recipelate" else mode == "recipefocus",
            shape_control=mode == "recipeshape",
            compare_rows=COMPARISONS.get(mode),
            encoder_rows=ENCODER_TRIALS.get(mode),
        )
    slots = {
        "soak": 4,
        "pair": 2,
        "branch": 3,
        "confidence": 3,
        "holdout": 3,
        "shared": 3,
        "link": 3,
        "tail": 3,
        "long": 3,
        "canonical": 3,
        "fastlive": 3,
    }.get(mode, 1)
    pages = (
        16
        if mode in ("long", "repeat", "stable", "canonical", "fastproof", "fastlive")
        else 4
    )
    pool = ContinuationPool.allocate(
        w.config,
        slots + 1,
        pages * slots,
        D,
        dspark=False,
    )
    pool.clear_for_preparation()
    if mode == "fastproof":
        from fast_probe import benchmark

        return benchmark(w, tables, pool, rt, coord, rank, pages)
    if mode in ("repeat", "stable"):
        from index_probe import benchmark

        return benchmark(
            w, tables, pool, rt, coord, rank, pages, stable=mode == "stable"
        )
    if mode in ("long", "canonical", "fastlive"):
        from long_lab import benchmark

        return benchmark(
            w,
            tables,
            pool,
            rt,
            coord,
            rank,
            pages,
            canonical=mode != "long",
            paired=mode == "fastlive",
        )
    if mode == "tail":
        from tail_lab import benchmark

        return benchmark(w, tables, pool, rt, coord, rank)
    if mode == "link":
        from link_lab import benchmark

        return benchmark(w, tables, pool, rt, coord, rank)
    if mode == "shared":
        from compact_lab import benchmark

        return benchmark(w, tables, pool, rt, coord, rank)
    if mode in ("branch", "confidence", "holdout"):
        from branch_lab import benchmark

        return benchmark(
            w,
            tables,
            pool,
            rt,
            coord,
            rank,
            scored=mode != "branch",
            holdout=mode == "holdout",
        )
    if mode in ("depth", "reads"):
        from depths import sweep

        return sweep(w, tables, pool, rt, coord, rank, mode)
    m = Metadata.allocate(W, 1, 4, D, samples=W)
    setmeta(m, 0, [1, 2, 3, 4, 5, 6, 7, 8])
    with PreparationSession(device=D, autotune=False) as session:
        arena = ScratchArena(D, overlap=False)
        scratch = Scratch.allocate(W, W, 3, D, engram_full_projection=False)
        log("preparing decoder")
        dec = PreparedDecoder(
            w,
            tables,
            scratch,
            m,
            pool,
            mode="verify",
            runtime=rt,
            vocabulary_runtime=rt,
            coordinator=coord,
            session=session,
            name="lab.verify",
            workspace=arena,
            vocabulary_parallel=True,
            mla_compute_mode="auto",
        )
        log("decoder", len(dec.layers), dec.aux_layers, torch.cuda.mem_get_info())
        from proposal import Projection

        project = Projection(w, session, arena, W)
        arena.finalize()
        session.freeze()
        dist.barrier()
        log("executing")
        raw = dec.table_requests(m)
        disk.stage()
        hidden, logits, aux, records = dec(m, prepublished_raw_history=raw)
        torch.cuda.synchronize()
        log(
            "forward",
            logits.shape,
            aux.shape,
            logits[:, :100].float().abs().max().item(),
        )
        dec.commit(m.lengths, records, m)
        torch.cuda.synchronize()
        assert pool.region("engram_history")[1].tolist() == [6, 7, 8]
        assert not pool.window(0)[0].any() and pool.window(0)[1].any()
        log("commit passed", project(aux).shape)
        if mode == "probe":
            from diagnose import probe

            probe(dec, pool, disk, m, rank)
        if mode in ("replay", "suite", "pair", "soak"):
            from generate import suite

            if mode in ("replay", "pair", "soak"):
                from replay import Replay

                dec = Replay(dec, rt, m, disk, pool)
            if mode == "soak":
                from overnight import soak

                soak(dec, pool, disk, m, project, rank, rt)
            elif mode == "pair":
                from paired import exercise_pair

                exercise_pair(dec, pool, disk, m, project, rank, rt)
            else:
                suite(dec, pool, disk, m, project, rank, rt)
        if mode == "verify":
            from generate import exercise

            exercise(dec, pool, disk, m, project, rank)
