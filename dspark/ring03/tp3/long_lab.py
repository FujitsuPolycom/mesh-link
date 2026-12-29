"""Sustained matched-seed replay with two different late branch depths."""

from contextlib import ExitStack
import json
from pathlib import Path
import time

import torch
from tokenizers import Tokenizer
from b12x.preparation import PreparationSession
from ignition.preparation.scratch import ScratchArena
from target import D, ROOT, log
from proposal import Remote
from depths import prepare, capture
from branch_lab import trial
from link_lab import Channel
from long_cases import schedule
from long_policy import RollingNoise


def memory():
    return {
        line.split(":")[0]: int(line.split()[1])
        for line in Path("/proc/self/status").read_text().splitlines()
        if line.startswith(("VmRSS:", "VmSwap:"))
    }


def benchmark(
    w, tables, pool, rt, coord, rank, pages, *, canonical=False, paired=False
):
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    cases = [
        (topic, tok.encode(text, add_special_tokens=False).ids, n, rep, seed, arms)
        for topic, text, n, rep, seed, arms in schedule(canonical=canonical)
    ]
    log("lengths", [(topic, len(prompt), n) for topic, prompt, n, *_ in cases])
    assert all(len(prompt) + n + 16 < pages * 128 for _, prompt, n, *_ in cases)
    with ExitStack() as stack:
        sess = stack.enter_context(PreparationSession(device=D, autotune=False))
        arena = ScratchArena(D, overlap=False)
        channel = Channel(rt, coord, sess)
        prepared = {
            k: prepare(
                stack,
                w,
                tables,
                pool,
                rt,
                coord,
                8,
                sess,
                arena,
                branches=k,
                pages=pages,
            )
            for k in (False, True, "pair")
        }
        arena.finalize()
        sess.freeze()
        channel.test(rank)
        catalogs = {}
        for implementation in ("dense", "fast") if paired else ("dense",):
            graphs = catalogs[implementation] = {}
            for k, p in prepared.items():
                if canonical:
                    from stable_index import StableIndex

                    if implementation == "fast":
                        from fast_index import FastIndex

                        reference = FastIndex(D)
                    else:
                        reference = StableIndex(D)
                    with reference.install():
                        graphs[k] = capture(p, rt, pool, 8)
                    assert len(reference.samples) == 24
                    # Retain each table and position tensor through the final replay.
                    graphs[k][2].index_owner = reference
                    graphs[k][2].selection_checks = reference.samples[-8:]
                else:
                    graphs[k] = capture(p, rt, pool, 8)
        peer = Remote(rank)
        peer.channel = channel
        peer.profile = True
        stack.callback(peer.close)
        # Wait for the 5090 before timing the first cold request. RoCE
        # peers cannot sit inside a GPU gather while rank zero connects.
        peer.connect()
        torch.distributed.barrier()
        log("draft connection ready")
        rows = []
        for topic, prompt, n, rep, seed, arms in cases:
            reference = None
            order = [("dense", a) for a in arms]
            if paired:
                order = []
                for a in arms:
                    if a == "target":
                        order.append(("fast", a))
                    elif a != "scored":
                        versions = ["dense", "fast"]
                        if (a == "later") ^ bool(rep == 1):
                            versions.reverse()
                        order.extend((v, a) for v in versions)
            for implementation, arm in order:
                graphs = catalogs[implementation]
                peer.seed = seed if arm != "target" else 0
                peer.late = arm in ("scored", "later")
                mode = "trim" if arm == "scored" else arm
                started = time.perf_counter()
                noise = RollingNoise(seed, D, rank) if seed else None
                try:
                    rec = trial(
                        graphs, pool, rank, peer, prompt, n, mode, rt, noise=noise
                    )
                finally:
                    if noise is not None:
                        noise.close()
                rec.update(
                    elapsed=time.perf_counter() - started,
                    implementation=implementation if canonical else "native",
                    topic=topic,
                    rep=rep,
                    seed=seed,
                    arm=arm,
                    temperature=float(bool(seed)),
                    link="roce",
                    text=tok.decode(rec["ids"]),
                    rss=memory(),
                    free=torch.cuda.mem_get_info()[0],
                )
                rows.append(rec)
                if reference is None:
                    reference = rec["ids"]
                diff = next(
                    (
                        j
                        for j, (a, b) in enumerate(
                            zip(reference, rec["ids"], strict=True)
                        )
                        if a != b
                    ),
                    None,
                )
                pairs = [s for s in rec["steps"] if len(s["paths"]) == 2]
                log(
                    topic,
                    rep,
                    seed,
                    implementation,
                    arm,
                    len(rec["steps"]),
                    round(rec["tps"], 2),
                    "pair wins",
                    sum(s["winner"] for s in pairs),
                    "/",
                    len(pairs),
                    "first diff",
                    diff,
                    "swap",
                    rec["rss"]["VmSwap"],
                )
                Path("branch.tmp").write_text(json.dumps(rows))
                Path("branch.tmp").replace("branch.json")
                if canonical:
                    checks = rec["selection_checks"]
                    if (
                        checks["invalid"]
                        or checks["score_changes"]
                        or ((paired or rep < 0) and diff is not None)
                    ):
                        raise AssertionError(
                            ("stable index check failed", checks, diff)
                        )
        log("finished", peer.seq, torch.cuda.max_memory_allocated(), memory())
