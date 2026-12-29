"""Paired verification on fixed token histories, with a separate full ID cross-check."""

from contextlib import ExitStack
from pathlib import Path
import json
import torch
from b12x.preparation import PreparationSession
from ignition.preparation.scratch import ScratchArena
from target import D, log
from depths import prepare, capture
from forward import setmeta
from stable_index import StableIndex
from fast_index import FastIndex


def benchmark(w, tables, pool, rt, coord, rank, pages):
    saved = json.loads(Path("fixed-canonical.json").read_text())
    rec = next(r for r in saved if r["topic"] == "maintenance" and r["arm"] == "target")
    fixed = rec["prompt"] + rec["ids"]
    assert len(fixed) == 1764
    rows = []
    with ExitStack() as stack:
        sess = stack.enter_context(PreparationSession(device=D, autotune=False))
        arena = ScratchArena(D, overlap=False)
        prep = prepare(stack, w, tables, pool, rt, coord, 8, sess, arena, pages=pages)
        arena.finalize()
        sess.freeze()
        methods = {
            "dense": StableIndex(D),
            "fast": FastIndex(D),
            "compare": FastIndex(D, crosscheck=True),
        }
        replays = {}
        for label, owner in methods.items():
            with owner.install():
                m, disk, replays[label], _ = capture(prep, rt, pool, 8)
            assert len(owner.samples) == 24
            log("captured", label, owner.status())
        pool.clear_for_preparation()
        state = [pool.backing, *pool.pages.values()]
        backup = [torch.empty_like(v) for v in state]

        def restore():
            for a, b in zip(state, backup, strict=True):
                a.copy_(b)

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        positions = {
            128,
            400,
            504,
            512,
            520,
            576,
            648,
            736,
            784,
            896,
            1016,
            1024,
            1032,
            1152,
            1280,
            1536,
            1728,
            1760,
        }
        for pos in range(0, len(fixed), 8):
            ids = fixed[pos : pos + 8]
            setmeta(m, pos, ids)
            history = replays["dense"].table_requests(m)
            disk.stage(prefetch=True)
            if pos in positions:
                for a, b in zip(state, backup, strict=True):
                    b.copy_(a)
            # Untimed cross-check on every block, including the partial tail.
            _, logits, aux, records = replays["compare"](
                m, prepublished_raw_history=history
            )
            counts = methods["compare"].status()
            if counts[1:3] != [0, 0]:
                raise AssertionError(("selection divergence", pos, counts))
            times = []
            if pos in positions:
                live = len(ids)
                original = (logits[:live].clone(), aux[:live].clone())
                for label in (
                    "dense",
                    "fast",
                    "fast",
                    "dense",
                    "fast",
                    "dense",
                    "dense",
                    "fast",
                ):
                    restore()
                    start.record()
                    _, actual, feedback, records = replays[label](
                        m, prepublished_raw_history=history
                    )
                    end.record()
                    end.synchronize()
                    ms = start.elapsed_time(end)
                    assert torch.equal(original[0], actual[:live]) and torch.equal(
                        original[1], feedback[:live]
                    ), (pos, label)
                    check = methods[label].status()
                    assert check[:3] == counts[:3], (pos, label, check, counts)
                    times.append((label, ms))
                log("paired", pos, counts, [round(t[1], 2) for t in times])
            replays["compare"].commit(m.lengths, records, m)
            rows.append(dict(pos=pos, live=len(ids), counts=counts, times=times))
        rt.check_health()
        Path("index-probe.json").write_text(json.dumps(rows))
        log(
            "finished",
            rank,
            len(rows),
            [
                s
                for s in Path("/proc/self/status").read_text().splitlines()
                if s.startswith(("VmSwap:", "VmRSS:"))
            ],
        )
