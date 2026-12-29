"""Real recipe prefill and a single retained-window handoff to the 5090."""

from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import torch
from tokenizers import Tokenizer
from b12x.preparation import PreparationSession
from ignition.preparation.scratch import ScratchArena
from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool
from qualify import deepseek41_remote as remote
from target import D, ROOT, Disk, log
from proposal import Remote, Projection
from depths import prepare, capture
from branch_lab import trial
from link_lab import Channel
from long_policy import RollingNoise
from long_cases import TASKS, STRESS
from long_lab import memory
from replay import Replay


def benchmark(
    w,
    tables,
    rt,
    coord,
    rank,
    *,
    check_only,
    api=False,
    custom=False,
    wide=False,
    compare_rows=None,
    encoder_rows=None,
    draft_test=False,
    horizon=False,
    shape_control=False,
    early=False,
    lens=False,
    focus=False,
):
    log("recipe qualification", remote.__file__)
    from hf_requests import API_CONTEXT, API_PREFILL

    pages = API_CONTEXT // 128 if api else 16
    if api:
        assert 128 * pages == API_CONTEXT <= w.config.text["max_position_embeddings"]
    pool = ContinuationPool.allocate(
        w.config, 2 if api else 4, pages if api else 3 * pages, D, dspark=False
    )
    pool.clear_for_preparation()
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    wide = wide or horizon or lens
    need_pair = draft_test or horizon or lens
    encoder_test = encoder_rows is not None
    if custom:
        from hf_requests import needs_history

        requests = json.loads(Path("prompt.json").read_text())
        wide = needs_history(requests)
        need_pair = any(r.get("draft_policy") == "balanced" for r in requests)
        size = requests[0].get("prefill_rows", 128)
        if any(
            r.get("encoder_prefill") and remote.encoder_blocks(len(r["ids"]), size)
            for r in requests
        ):
            encoder_rows = size
    with ExitStack() as stack:
        sess = stack.enter_context(PreparationSession(device=D, autotune=False))
        arena = ScratchArena(D, overlap=False)
        channel = Channel(rt, coord, sess, words=32 if horizon else 24)
        sizes = (
            (encoder_rows,)
            if encoder_rows
            else (
                (128, compare_rows)
                if compare_rows
                else ((requests[0].get("prefill_rows", 128) if custom else 128),)
            )
        )
        if api:
            sizes = (API_PREFILL,)
        prefills = {}
        encoder_op = None
        for size in sizes:
            view = replace(
                tables,
                inputs={
                    key: replace(
                        t,
                        hashes=t.hashes[:size],
                        weights=t.weights[: size * t.hashes.shape[1]],
                        scales=t.scales[: size * t.hashes.shape[1]],
                    )
                    for key, t in tables.inputs.items()
                },
            )
            m, decoder = remote.prepare(
                w, view, pool, rt, coord, sess, arena, pages, capacity=size
            )
            disk = Disk(view)
            stack.callback(disk.close)
            prefills[size] = (m, disk, decoder)
            if encoder_rows:
                enc_meta, enc_decoder = remote.prepare(
                    w,
                    view,
                    pool,
                    rt,
                    coord,
                    sess,
                    arena,
                    pages,
                    capacity=size,
                    encoder_only=True,
                )
                encoder_op = (enc_meta, disk, enc_decoder, None)
        preproject = Projection(w, sess, arena, 128)
        log("prepared prefill", torch.cuda.mem_get_info())
        prepared = {
            key: prepare(
                stack,
                w,
                tables,
                pool,
                rt,
                coord,
                8,
                sess,
                arena,
                branches=key,
                pages=pages,
            )
            for key in (
                (False,)
                if api
                else (False, True, "pair")
                if need_pair
                else (False, True)
            )
        }
        if horizon and not early:
            for n in (12, 16):
                for kind in (False, "pair"):
                    prepared[n, kind] = prepare(
                        stack,
                        w,
                        tables,
                        pool,
                        rt,
                        coord,
                        n,
                        sess,
                        arena,
                        branches=kind,
                        pages=pages,
                    )
        arena.finalize()
        # Resolve lazy BF16 projection variants for every shape before
        # freezing resolution. Capture and replay remain fully frozen.
        with torch.cuda.stream(torch.cuda.Stream()):
            for meta, stage, op, project in [
                *(
                    (m, disk, decoder, preproject)
                    for m, disk, decoder in prefills.values()
                ),
                *prepared.values(),
                *([encoder_op] if encoder_op else []),
            ]:
                pool.clear_for_preparation()
                history = op.table_requests(meta)
                stage.stage(prefetch=True)
                _, _, feedback, _ = op(meta, prepublished_raw_history=history)
                if project is not None:
                    project(feedback)
                else:
                    assert feedback is None
                torch.cuda.synchronize()
                log(
                    "resolved",
                    tuple(feedback.shape) if feedback is not None else "encoder",
                )
        sess.freeze()
        channel.test(rank)
        if wide:
            from hf_history import PromptReplay, checked_capture, validate_selection
        graphs = {}
        for size, (m, disk, decoder) in prefills.items():
            pool.clear_for_preparation()
            if wide:
                pre = checked_capture(
                    lambda m=m, disk=disk, decoder=decoder: PromptReplay(
                        decoder, rt, m, disk, pool
                    ),
                    D,
                    prefill=True,
                )
            else:
                pre = Replay(decoder, rt, m, disk, pool)
            log("prefill outputs", size, pre.out[1].shape, pre.out[2].shape)
            assert pre.out[1].shape == (1, 43136)
            assert preproject(pre.out[2]).shape == (128, 1536)
            graphs[size] = remote.RemotePrefill(m, disk.stage, pre, preproject)
        if encoder_op:
            meta, disk, op, _ = encoder_op
            pool.clear_for_preparation()
            encoder = checked_capture(
                lambda: PromptReplay(op, rt, meta, disk, pool),
                D,
                prefill=True,
                encoder=True,
            )
            encoder.checks = graphs[encoder_rows].replay.checks
            log("encoder graph ready", encoder_rows, torch.cuda.mem_get_info())
        taps = {}
        for key, op in prepared.items():
            if lens and rank == 0:
                from lens_trial import Taps

                taps[key] = Taps(op[2], w, focus=focus)
            n = op[0].token_ids.numel()
            graphs[key] = (
                checked_capture(lambda op=op: capture(op, rt, pool, n), D)
                if wide
                else capture(op, rt, pool, n)
            )
        if api:
            from api_trial import run as serve

            return serve(graphs, pool, rank, channel, rt, tok)
        if lens:
            from lens_trial import run as readouts

            return readouts(graphs, taps, pool, rank, channel, rt)
        if horizon:
            if shape_control:
                from shape_trial import run

                return run(graphs, pool, rank, channel, rt)
            from horizon_trial import run

            return run(graphs, pool, rank, channel, rt, tok, early=early)
        peer = Remote(rank)
        peer.channel = channel
        peer.profile = True
        stack.callback(peer.close)
        if not check_only:
            peer.connect()
        torch.distributed.barrier()
        base = tok.encode(TASKS[2][1], add_special_tokens=False).ids
        cases = [
            ("short", tok.encode(TASKS[0][1], add_special_tokens=False).ids, 48),
            ("full", base[:128], 32),
            ("partial", base[:129], 48),
            ("multi", base, 64),
            ("reset", base[:17], 32),
        ]
        if wide:
            stress = tok.encode(STRESS[1], add_special_tokens=False).ids
            cases = [
                ("edge", stress[:513], 32),
                ("dispatch", base, 384),
                ("maintenance", stress, 1024),
                ("limit", (stress * 3)[:1903], 128),
                ("reset", base[:17], 32),
            ]
        if compare_rows:
            cases = [
                ("warm", base[:99], 16),
                ("tail", (stress * 2)[: compare_rows + 1], 32),
                ("dispatch", base, 48),
                ("maintenance", stress, 64),
                ("limit", (stress * 3)[:1903], 48),
                ("reset", base[:17], 16),
            ]
        if encoder_test:
            import hf_encoder

            cases = hf_encoder.cases(stress, encoder_rows)
        if draft_test:
            from draft_cases import prompts, draft_order

            cases = [
                (name, tok.encode(text, add_special_tokens=False).ids, n)
                for name, text, n in prompts()
            ]
        if custom:
            cases = [
                (f"prompt-{j}", r["ids"], r["tokens"]) for j, r in enumerate(requests)
            ]
        results = []
        for i, (topic, prompt, n) in enumerate(cases):
            reference = {}
            state_check = None
            order = [(size, "target", 0, False) for size in sizes]
            if not check_only:
                for rep in range(2 if compare_rows else 1):
                    for size in sizes if (i + rep) % 2 == 0 else sizes[::-1]:
                        order.append((size, "trim", rep, False))
            if encoder_test:
                order = hf_encoder.order(i, encoder_rows)
                if remote.encoder_blocks(len(prompt), encoder_rows):
                    state_check = hf_encoder.compare_state(
                        graphs[encoder_rows], encoder, pool, prompt
                    )
                    log(topic, "state", state_check)
            planned = (
                draft_order(i)
                if draft_test
                else [
                    (size, arm, rep, opt, "standard") for size, arm, rep, opt in order
                ]
            )
            for size, arm, rep, optimized, variant in planned:
                if custom and arm == "trim":
                    variant = requests[i].get("draft_policy", "standard")
                    optimized = bool(
                        encoder_rows
                        and requests[i].get("encoder_prefill")
                        and remote.encoder_blocks(len(prompt), size)
                    )
                graphs["prefill"] = (
                    replace(graphs[size], encoder=encoder)
                    if optimized
                    else graphs[size]
                )
                pre = graphs[size].replay
                seed = (
                    requests[i]["seed"]
                    if custom
                    else {"dispatch": 4702, "maintenance": 7138}.get(topic, 721 + i)
                )
                if draft_test:
                    seed = 8180 + i
                peer.seed = seed
                peer.prefetch = variant in ("ahead", "balanced")
                peer.balanced = variant == "balanced"
                noise = RollingNoise(seed, D, rank)
                try:
                    r = trial(graphs, pool, rank, peer, prompt, n, arm, rt, noise=noise)
                finally:
                    noise.close()
                if wide:
                    r["prompt_checks"] = pre.finish(len(prompt))
                    validate_selection(r)
                if arm == "target":
                    reference[size] = r["ids"]
                same = r["ids"] == reference[size]
                r.update(
                    topic=topic,
                    variant=variant,
                    encoder_enabled=optimized,
                    state_check=state_check,
                    capacity=size,
                    seed=seed,
                    arm=arm,
                    rep=rep,
                    temperature=1.0,
                    text=tok.decode(
                        r["ids"][: r["ids"].index(1)]
                        if custom and 1 in r["ids"]
                        else r["ids"]
                    ),
                    rss=memory(),
                    free=torch.cuda.mem_get_info()[0],
                    matched=same,
                )
                results.append(r)
                Path("branch.tmp").write_text(json.dumps(results))
                Path("branch.tmp").replace("branch.json")
                log(
                    topic,
                    variant,
                    size,
                    arm,
                    "prompt",
                    len(prompt),
                    "out",
                    len(r["ids"]),
                    "same",
                    same,
                    "rounds",
                    len(r["steps"]),
                    memory(),
                )
        log("finished", peer.seq, memory())
        assert all(
            r["matched"] and not (r["state_check"] or {}).get("differences")
            for r in results
        )
