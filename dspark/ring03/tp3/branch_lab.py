"""Three distinct continuations packed into one ordinary eight-row TP3 pass."""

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
from target import D, ROOT, log
from forward import setmeta
from proposal import consensus, Remote, accept
from depths import prepare, capture
from branches import (
    split,
    select,
    fork_next,
    choose_path,
    compact_paths,
    compact_select,
)


def set_paths(m, pos, paths):
    def t(x):
        return torch.tensor(x, device=D)

    # Metadata.set assumes equal sample counts. Populate the ragged attention
    # rows with a scratch view, then request a logit for every packed position.
    replace(m, sample_indices=m.sample_indices[:6]).set(
        t([pos] * 3),
        t([3, 3, 2]).int(),
        t([1, 2, 3]),
        torch.arange(m.page_table.numel(), device=D, dtype=torch.int32).view(3, -1),
        t([paths[0], paths[1], paths[2] + [0]]),
        t([3]).int(),
    )
    m.sample_indices.copy_(torch.arange(8, device=D))


def set_pair(m, pos, paths):
    lengths = list(map(len, paths))
    rows = m.token_ids.numel()
    if (rows, lengths) not in (
        (8, [5, 3]),
        (8, [6, 2]),
        (8, [4, 4]),
        (12, [9, 3]),
        (16, [13, 3]),
    ):
        raise ValueError("bad branch widths")
    m.set(
        torch.tensor([pos, pos], device=D),
        torch.tensor(lengths, device=D, dtype=torch.int32),
        torch.tensor([1, 2], device=D),
        torch.arange(m.page_table.numel(), device=D, dtype=torch.int32).view(2, -1),
        torch.tensor(
            [p + [0] * (m.max_query_tokens - len(p)) for p in paths], device=D
        ),
        torch.tensor([2], device=D, dtype=torch.int32),
    )
    m.sample_indices.copy_(torch.arange(rows, device=D))


def copy_state(pool, src, dst, pages=4):
    pool.backing[dst].copy_(pool.backing[src])
    a, b = (src - 1) * pages, (dst - 1) * pages
    for tensor in pool.pages.values():
        tensor[b : b + pages].copy_(tensor[a : a + pages])


def trial(graphs, pool, rank, peer, prompt, limit, mode, rt, *, noise=None):
    from tail_policy import allocate, choose_pair, balanced_offer
    from long_policy import later_offer, verify_later

    pages = graphs[False][0].page_table.shape[1]
    started = time.perf_counter()
    first_ready = None

    pool.clear_for_preparation()
    pos = 0
    trace = []
    prefix = []
    selections = []

    def step(paths, checking):
        nonlocal pos, first_ready
        fork = len(paths) > 1
        key = (
            "short"
            if mode == "hybrid" and checking and not fork and len(paths[0]) == 4
            else fork
        )
        pair = len(paths) == 2
        if pair:
            key = "pair"
        if mode == "horizon" and peer.rows > 8:
            key = (peer.rows, key)
        if mode == "target" and "target_schedule" in graphs:
            rows = graphs["target_schedule"][pos - len(prompt)]
            if rows > 8:
                key = (rows, False)
        compact = fork and mode in ("shared", "always_shared")
        m, disk, dec, project = graphs["shared" if compact else key]
        begin = time.perf_counter()
        if fork:
            for dst in range(2, len(paths) + 1):
                copy_state(pool, 1, dst, pages)
            if pair:
                set_pair(m, pos, paths)
            elif compact:
                from shared import set_shared

                set_shared(m, pos, paths)
                eh = pool.region("engram_history")
                eh[2:4, :2].copy_(eh[1, 1:].expand(2, 2))
                eh[2:4, 2].fill_(paths[0][0])
            else:
                set_paths(m, pos, paths)
        else:
            setmeta(m, pos, paths[0])
        history = dec.table_requests(m)
        disk.stage(prefetch=True)
        _, logits, aux, records = dec(m, prepublished_raw_history=history)
        if hasattr(dec, "selection_checks"):
            selections.append(torch.cat(dec.selection_checks))
        vote_start = time.perf_counter()
        perturb = None
        if noise is not None and (checking or pos + len(paths[0]) == len(prompt)):
            # Duplicate anchor rows and all siblings share the same random
            # vector at a given depth, even when packed at different offsets.
            perturb = (
                torch.cat([noise[pos : pos + len(p)] for p in paths])
                if fork
                else noise[pos : pos + len(logits)]
            )
        choices = consensus(logits, rank, peer.channel, perturb)
        vote_end = time.perf_counter()
        if not checking:
            winner, start = 0, 0
            count = len(paths[0])
            emitted = [choices[count - 1]]
        else:
            if mode == "horizon":
                from horizon import select as pick

                winner, start, emitted = pick(paths, choices, limit - len(ids))
            elif pair and mode == "later":
                winner, start, emitted = verify_later(paths, choices)
            elif pair:
                winner, start, emitted = choose_pair(paths, choices)
            elif compact:
                winner, take, emitted = compact_select(paths, choices)
            elif fork:
                winner, start, emitted = select(paths, choices)
            else:
                if mode in ("trim", "reinvest", "target", "later"):
                    emitted = [choices[0]]
                    for token in paths[0][1:]:
                        if emitted[-1] != token:
                            break
                        emitted.append(choices[len(emitted)])
                    winner, start = 0, 0
                else:
                    winner, start, emitted = 0, 0, accept(choices, paths[0][1:])
            count = len(emitted)
        counts = [0] * len(paths)
        counts[winner] = count - int(compact and winner != 0)
        dec.commit(torch.tensor(counts, device=D, dtype=m.lengths.dtype), records, m)
        if winner:
            copy_state(pool, winner + 1, 1, pages)
            if compact:
                # Alternate rows start one position later. Commit R's staged window too.
                dec.window_commit(
                    torch.tensor([1, 0, 0], device=D, dtype=m.lengths.dtype),
                    staging=records[0],
                    rows=m.state_rows,
                    starts=m.starts,
                )
        expected = (history[0 if compact else winner].tolist() + paths[winner][:count])[
            -3:
        ]
        if pool.region("engram_history")[1].tolist() != expected:
            raise AssertionError("wrong history")
        entry = dict(
            position=pos,
            paths=paths,
            choices=choices,
            fork=fork,
            winner=winner,
            emitted=emitted,
            committed=count,
        )
        (trace if checking else prefix).append(entry)
        if mode == "horizon":
            entry["rows"] = peer.rows
            if len(ids) + count == limit:
                entry.update(proposed=[], seconds=time.perf_counter() - begin)
                pos += count
                return emitted, []
            kv = project(aux)[start : start + count]
            if not torch.isfinite(kv).all():
                raise ValueError("nonfinite projection")
            rpc_start = time.perf_counter()
            drafts = peer.offer(pos, kv, emitted[-1], winner)
            entry.update(
                proposed=drafts,
                seconds=time.perf_counter() - begin,
                rpc_ms=(time.perf_counter() - rpc_start) * 1000,
            )
            pos += count
            return emitted, drafts
        need = checking or pos + count == len(prompt)
        if not checking and need:
            first_ready = time.perf_counter() - started
        if mode == "target":
            entry.update(proposed=[], seconds=time.perf_counter() - begin)
            pos += count
            return emitted, []
        scored = need and mode in (
            "confidence",
            "hybrid",
            "shared",
            "trim",
            "reinvest",
            "later",
        )
        want = scored or (need and (mode == "always_shared" or fork_next(mode, trace)))
        projected = project(aux)
        kv = (
            projected.index_select(0, torch.tensor(take, device=D))
            if compact
            else projected[start : start + count]
        )
        if not torch.isfinite(kv).all():
            raise ValueError("nonfinite projection")
        rpc_start = time.perf_counter()
        reply = peer.request(pos, kv, emitted[-1], branches=want, confidence=scored)
        if getattr(peer, "profile", False):
            entry.update(
                vote_ms=(vote_end - vote_start) * 1000,
                rpc_ms=(time.perf_counter() - rpc_start) * 1000,
            )
        if scored:
            candidates, chances = reply
            choice = choose_path(chances[:10], allow_short=mode == "hybrid")
            if mode in ("trim", "reinvest", "later"):
                drafts = allocate(
                    candidates,
                    chances,
                    "reinvest" if mode == "reinvest" else "trim",
                    choice,
                )
                if mode == "later":
                    drafts = later_offer(candidates, chances, drafts)
                if getattr(peer, "balanced", False):
                    drafts = balanced_offer(candidates, chances, drafts)
            else:
                drafts = candidates[:choice]
            entry.update(chances=chances, candidates=candidates)
        else:
            drafts = reply
        entry.update(proposed=drafts, seconds=time.perf_counter() - begin)
        pos += count
        return emitted, drafts

    assert 0 < len(prompt) and len(prompt) + limit + 16 < 128 * pages
    dist.barrier()
    if "prefill" in graphs:
        pre = graphs["prefill"]
        logits, feedback = pre.run(prompt, draft=mode != "target")
        pos = len(prompt)
        perturb = noise[pos - 1 : pos] if noise is not None else None
        first = consensus(logits, rank, peer.channel, perturb)
        first_ready = time.perf_counter() - started
        if pool.region("engram_history")[1].tolist() != ([0] * 3 + prompt)[-3:]:
            raise AssertionError("wrong prompt history")
        handoff = dict(position=pos, emitted=first)
        drafts = []
        if mode == "horizon":
            offset, kv = feedback.finish(pre.project)
            drafts = peer.offer(offset, kv, first[0], 0, prefix=True)
            handoff.update(offset=offset, rows=len(kv))
        elif feedback is not None:
            offset, kv = feedback.finish(pre.project)
            candidates, chances = peer.request(
                offset, kv, first[0], branches=True, confidence=True, prefix=True
            )
            drafts = allocate(
                candidates, chances, "trim", choose_path(chances, allow_short=False)
            )
            if getattr(peer, "balanced", False):
                drafts = balanced_offer(candidates, chances, drafts)
            handoff.update(
                offset=offset, rows=len(kv), candidates=candidates, chances=chances
            )
        handoff.update(proposed=drafts)
        prefix.append(handoff)
    else:
        for i in range(0, len(prompt), 8):
            first, drafts = step([prompt[i : i + 8]], False)
    ids = first.copy()
    begin = time.perf_counter()
    while len(ids) < limit:
        convert = compact_paths if mode in ("shared", "always_shared") else split
        if drafts and isinstance(drafts[0], list):
            paths = [[ids[-1], *p] for p in drafts]
        else:
            paths = (
                convert(ids[-1], drafts) if len(drafts) == 11 else [[ids[-1], *drafts]]
            )
        answer, drafts = step(paths, True)
        ids.extend(answer)
    duration = time.perf_counter() - begin
    rt.check_health()
    extra = {}
    if selections:
        assert len(selections) == (0 if "prefill" in graphs else len(prefix)) + len(
            trace
        )
        sample = torch.cat(selections)
        extra["selection_checks"] = dict(
            calls=len(selections),
            active=int((sample[:, 0] > 0).sum()),
            invalid=int((sample[:, 1] == 0).sum()),
            score_changes=int((sample[:, 2] == 0).sum()),
            tied_rows=int(sample[:, 3].sum()),
        )
    return dict(
        mode=mode,
        prompt=prompt,
        ids=ids[:limit],
        steps=trace,
        prefill=prefix,
        first_ready=first_ready,
        prefill_seconds=begin - started,
        seconds=duration,
        tps=(limit - 1) / duration,
        **extra,
    )


def benchmark(w, tables, pool, rt, coord, rank, *, scored=False, holdout=False):
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    with ExitStack() as stack:
        sess = stack.enter_context(PreparationSession(device=D, autotune=False))
        arena = ScratchArena(D, overlap=False)
        prepared = {
            f: prepare(stack, w, tables, pool, rt, coord, 8, sess, arena, branches=f)
            for f in (False, True)
        }
        if scored:
            prepared["short"] = prepare(
                stack, w, tables, pool, rt, coord, 4, sess, arena
            )
        arena.finalize()
        sess.freeze()
        graphs = {
            f: capture(p, rt, pool, 4 if f == "short" else 8)
            for f, p in prepared.items()
        }
        peer = Remote(rank)
        stack.callback(peer.close)
        results = []

        def case(topic, text, limit, policy, rep):
            ids = tok.encode(text, add_special_tokens=False).ids
            rec = trial(graphs, pool, rank, peer, ids, limit, policy, rt)
            rec.update(topic=topic, rep=rep, text=tok.decode(rec["ids"]))
            results.append(rec)
            log(
                topic,
                policy,
                rep,
                len(rec["steps"]),
                sum(x["winner"] > 0 for x in rec["steps"]),
                round(rec["tps"], 2),
                repr(rec["text"][:45]),
            )
            Path("branch.tmp").write_text(json.dumps(results))
            Path("branch.tmp").replace("branch.json")

        for mode in (
            ("linear", "confidence", "hybrid") if scored else ("linear", "fork")
        ):
            case(
                "smoke",
                "The first ten powers of two, beginning with 1, are 1, 2, 4,",
                24,
                mode,
                -1,
            )
        tasks = [
            (
                "story",
                "Write an original short story set in an observatory on the Moon.\n\nAt three in the morning, Mara noticed that one of the stars had moved.",
                80,
            ),
            (
                "list",
                "Continue the sequence by spelling out the integers in English, with one number per line.\n1. one\n2. two\n3. three\n4. four\n",
                104,
            ),
            (
                "code",
                "Implement an LRU cache in Python.\n\n```python\nfrom collections import OrderedDict\n\nclass LRUCache:\n",
                80,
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
        orders = (
            [
                ("linear", "adaptive", "hybrid", "confidence"),
                ("adaptive", "confidence", "linear", "hybrid"),
                ("confidence", "hybrid", "adaptive", "linear"),
                ("hybrid", "linear", "confidence", "adaptive"),
            ]
            if scored
            else [
                ("linear", "fork", "adaptive"),
                ("adaptive", "linear", "fork"),
                ("fork", "adaptive", "linear"),
            ]
        )
        if holdout:
            from fresh_prompts import TASKS

            for rep in range(2):
                for i, (name, prompt) in enumerate(TASKS):
                    order = ("linear", "confidence")
                    if (rep + i) % 2:
                        order = order[::-1]
                    for mode in order:
                        case(name, prompt, 64, mode, rep)
        else:
            for rep, order in enumerate(orders):
                for task in tasks:
                    for mode in order:
                        case(*task, mode, rep)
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
