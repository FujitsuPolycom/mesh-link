"""Paired TP3 trial. Temperature affects target draws independently of drafting."""

from contextlib import ExitStack
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from b12x.preparation import PreparationSession
from ignition.preparation.scratch import ScratchArena
from target import D, ROOT, log
from proposal import Remote
from depths import prepare, capture
from branch_lab import trial
from fresh_prompts import TASKS
from link_lab import Channel
from tail_policy import LIMIT, noise_table


def benchmark(w, tables, pool, rt, coord, rank):
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    with ExitStack() as stack:
        sess = stack.enter_context(PreparationSession(device=D, autotune=False))
        arena = ScratchArena(D, overlap=False)
        channel = Channel(rt, coord, sess)
        prepared = {
            k: prepare(stack, w, tables, pool, rt, coord, 8, sess, arena, branches=k)
            for k in (False, True, "pair")
        }
        arena.finalize()
        sess.freeze()
        channel.test(rank)
        graphs = {k: capture(p, rt, pool, 8) for k, p in prepared.items()}
        peer = Remote(rank)
        peer.channel = channel
        peer.profile = True
        stack.callback(peer.close)
        rows = []

        def group(topic, text, limit, rep, seed, arms):
            prompt = tok.encode(text, add_special_tokens=False).ids
            assert len(prompt) + limit + 16 < LIMIT
            noise = noise_table(seed, D, rank) if seed else None
            for arm in arms:
                peer.seed = seed if arm not in ("uncoupled", "target") else 0
                mode = "confidence" if arm == "uncoupled" else arm
                rec = trial(
                    graphs, pool, rank, peer, prompt, limit, mode, rt, noise=noise
                )
                rec.update(
                    topic=topic,
                    rep=rep,
                    seed=seed,
                    arm=arm,
                    link="roce",
                    temperature=float(bool(seed)),
                    text=tok.decode(rec["ids"]),
                )
                rows.append(rec)
                log(
                    topic,
                    rep,
                    seed,
                    arm,
                    len(rec["steps"]),
                    round(rec["tps"], 2),
                    repr(rec["text"][:35]),
                )
                Path("branch.tmp").write_text(json.dumps(rows))
                Path("branch.tmp").replace("branch.json")

        for seed in (0, 97):
            group(
                "warm",
                "The first powers of two are 1, 2, 4,",
                24,
                -1,
                seed,
                ["target", "confidence", "trim", "reinvest"],
            )
        for rep in range(2):
            for i, (topic, text) in enumerate(TASKS):
                for temp in [1, 0] if (rep + i) % 2 == 0 else [0, 1]:
                    seed = (1234 + i + 100 * rep) if temp else 0
                    arms = ["confidence", "trim", "reinvest"]
                    if temp:
                        arms.insert(0, "uncoupled")
                    offset = i % len(arms)
                    arms = arms[offset:] + arms[:offset]
                    if rep:
                        arms.reverse()
                    if rep == 0 and i in (0, 2, 4, 6):
                        arms.append("target")
                    group(topic, text, 64, rep, seed, arms)
        log(
            "finished",
            peer.seq,
            torch.cuda.max_memory_allocated(),
            [
                s
                for s in Path("/proc/self/status").read_text().splitlines()
                if s.startswith(("VmSwap:", "VmRSS:"))
            ],
        )
