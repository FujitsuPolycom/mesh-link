"""TP3 C1 comparison of three and seven live proposals on the same weights."""

from contextlib import ExitStack
from dataclasses import replace
import json
import time
from pathlib import Path

import torch
import torch.distributed as dist
from tokenizers import Tokenizer
from b12x.preparation import PreparationSession
from ignition.preparation.scratch import ScratchArena
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoder, Scratch
from target import D, log, ROOT, Disk
from forward import setmeta
from proposal import Projection, Remote, accept, consensus
from replay import Replay
from policy import Depth


def prepare(
    stack, w, tables, pool, rt, coord, n, sess, arena, *, branches=False, pages=4
):
    view = replace(
        tables,
        inputs={
            k: replace(
                v,
                weights=v.weights[: n * v.hashes.shape[1]],
                scales=v.scales[: n * v.hashes.shape[1]],
                hashes=v.hashes[:n],
            )
            for k, v in tables.inputs.items()
        },
    )
    disk = Disk(view)
    stack.callback(disk.close)
    if branches == "pair":
        from branch_lab import set_pair

        m = Metadata.allocate(n, 2, pages, D, samples=n, max_query_tokens=max(6, n - 3))
        set_pair(m, 0, [list(range(1, n - 2)), [1, 6, 7]])
    elif branches == "shared":
        from shared import set_shared

        m = Metadata.allocate(8, 3, 4, D, samples=8, max_query_tokens=4)
        set_shared(m, 0, [[1, 2, 3, 4], [1, 5, 6], [1, 7, 8]])
    elif branches:
        from branch_lab import set_paths

        m = Metadata.allocate(n, 3, pages, D, samples=n, max_query_tokens=3)
        set_paths(m, 0, [[1, 2, 3], [1, 4, 5], [1, 6]])
    else:
        m = Metadata.allocate(n, 1, pages, D, samples=n)
        setmeta(m, 0, list(range(1, n + 1)))
    scratch = Scratch.allocate(n, n, 3, D, engram_full_projection=False)
    dec = PreparedDecoder(
        w,
        view,
        scratch,
        m,
        pool,
        mode="verify",
        runtime=rt,
        vocabulary_runtime=rt,
        coordinator=coord,
        session=sess,
        name="shared"
        if branches == "shared"
        else (
            f"depth{n}.pair"
            if branches == "pair"
            else f"depth{n}.branches"
            if branches
            else f"depth{n}"
        ),
        workspace=arena,
        vocabulary_parallel=True,
        mla_compute_mode="auto",
    )
    if branches == "shared":
        from shared import install

        install(dec, w, pool, rt, coord, sess, arena)
    proj = Projection(w, sess, arena, n)
    return m, disk, dec, proj


def capture(prepared, rt, pool, n):
    m, disk, dec, proj = prepared
    pool.clear_for_preparation()
    dist.barrier()
    replay = Replay(dec, rt, m, disk, pool)
    assert replay.out[1].shape == (n, 43136)
    assert proj(replay.out[2]).shape == (n, 1536)
    torch.cuda.synchronize()
    log("captured rows", n)
    return m, disk, replay, proj


def trial(graphs, pool, rank, peer, prompt, limit, mode, rt, *, hint_pattern=None):
    pool.clear_for_preparation()
    pos = 0
    policy = Depth(mode)
    trace = []

    def step(input_ids, checking):
        nonlocal pos
        n = len(input_ids) if checking else 8
        m, disk, dec, proj = graphs[n]
        start = time.perf_counter()
        setmeta(m, pos, input_ids)
        history = dec.table_requests(m)
        prefetch = (
            hint_pattern is not None and hint_pattern[len(trace) % len(hint_pattern)]
        )
        disk.stage(prefetch=prefetch)
        staged = time.perf_counter()
        a.record()
        _, logits, aux, records = dec(m, prepublished_raw_history=history)
        b.record()
        choices = consensus(logits, rank)
        voted = time.perf_counter()
        if checking:
            answer = accept(choices, input_ids[1:])
            count = len(answer)
            policy.observe(n - 1, count - 1)
        else:
            count = len(input_ids)
            answer = [choices[count - 1]]
        dec.commit(torch.tensor([count], device=D, dtype=m.lengths.dtype), records, m)
        if (
            pool.region("engram_history")[1].tolist()
            != (history[0].tolist() + input_ids[:count])[-3:]
        ):
            raise AssertionError("committed history differs")
        kv = proj(aux)[:count]
        if not torch.isfinite(kv).all():
            raise ValueError("nonfinite feedback")
        projected = time.perf_counter()
        guesses = peer.request(pos, kv, answer[-1])
        end = time.perf_counter()
        trace.append(
            dict(
                position=pos,
                prefetch=prefetch,
                rows=n,
                inputs=input_ids,
                emitted=answer.copy(),
                committed=count,
                prefill=not checking,
                verifier_ms=a.elapsed_time(b),
                total_ms=1000 * (end - start),
                stage_ms=1000 * (staged - start),
                vote_and_verify_ms=1000 * (voted - staged),
                commit_project_ms=1000 * (projected - voted),
                rpc_ms=1000 * (end - projected),
            )
        )
        pos += count
        return answer, guesses

    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    assert len(prompt) + limit + 8 < 512
    dist.barrier()
    start = time.perf_counter()
    for off in range(0, len(prompt), 8):
        emitted, guesses = step(prompt[off : off + 8], False)
    before = time.perf_counter()
    while len(emitted) < limit:
        answers, guesses = step([emitted[-1]] + guesses[: policy.choose()], True)
        emitted.extend(answers)
    end = time.perf_counter()
    torch.cuda.synchronize()
    rt.check_health()
    return dict(
        mode=mode,
        prompt=prompt,
        ids=emitted[:limit],
        steps=trace,
        decode_seconds=end - before,
        prefill_seconds=before - start,
        decode_tps=(limit - 1) / (end - before),
    )


def sweep(w, tables, pool, rt, coord, rank, experiment="depth"):
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    with ExitStack() as stack:
        session = stack.enter_context(PreparationSession(device=D, autotune=False))
        arena = ScratchArena(D, overlap=False)
        prepared = {
            n: prepare(stack, w, tables, pool, rt, coord, n, session, arena)
            for n in (8, 4)
        }
        arena.finalize()
        session.freeze()
        graphs = {n: capture(v, rt, pool, n) for n, v in prepared.items()}
        peer = Remote(rank)
        stack.callback(peer.close)
        if experiment == "reads":
            from live_reads import compare

            return compare(graphs, pool, rank, peer, tok, rt)
        results = []

        def run(topic, text, limit, mode, rep):
            prompt = tok.encode(text, add_special_tokens=False).ids
            rec = trial(graphs, pool, rank, peer, prompt, limit, mode, rt)
            rec.update(topic=topic, repeat=rep, text=tok.decode(rec["ids"]))
            results.append(rec)
            steps = [x for x in rec["steps"] if not x["prefill"]]
            log(
                topic,
                mode,
                rep,
                len(steps),
                sum(x["rows"] == 4 for x in steps),
                round(rec["decode_tps"], 2),
                repr(rec["text"][:58]),
            )
            Path("depth.tmp").write_text(json.dumps(results))
            Path("depth.tmp").replace("depth.json")

        power = "The first ten powers of two, beginning with 1, are 1, 2, 4,"
        for mode in ("full", "short", "adaptive"):
            run("warm", power, 24, mode, -1)
        cases = [
            (
                "story",
                "Write an original short story set in an observatory on the Moon.\n\nAt three in the morning, Mara noticed that one of the stars had moved.",
                80,
            ),
            (
                "list",
                "Continue the sequence by spelling out the integers in English, with one number per line.\n1. one\n2. two\n3. three\n4. four\n",
                144,
            ),
            (
                "code",
                "Implement an LRU cache in Python.\n\n```python\nfrom collections import OrderedDict\n\nclass LRUCache:\n",
                96,
            ),
            (
                "summary",
                "Summarize the following report in a short paragraph.\n"
                + "".join(
                    f"Run {i} had {i % 4} retransmits and {21 + i % 9} ms latency. "
                    for i in range(11)
                )
                + "\nSummary:\n",
                64,
            ),
        ]
        for rep, order in enumerate(
            [
                ("full", "short", "adaptive"),
                ("adaptive", "full", "short"),
                ("short", "adaptive", "full"),
            ]
        ):
            for topic, text, limit in cases:
                for mode in order:
                    run(topic, text, limit, mode, rep)
        log(
            "done",
            peer.seq,
            torch.cuda.max_memory_allocated(),
            [
                s
                for s in Path("/proc/self/status").read_text().splitlines()
                if s.startswith(("VmRSS:", "VmSwap:"))
            ],
        )
