"""Repeat the same target forward while restoring cache bytes, without any peer."""

from contextlib import ExitStack
import json
from pathlib import Path

import torch
from b12x.preparation import PreparationSession
from ignition.preparation.scratch import ScratchArena
from target import D, log
from depths import prepare, capture
from forward import setmeta


def observe(dec):
    # Instrument existing Python objects during lab capture only. Copy at
    # the producing layer, before a subsequent layer can reuse the scratch.
    captured = {}
    for i in (2, 8, 14, 20, 24, 28, 32, 36):
        attn = dec.layers[i].attention
        original = attn._run

        def probe(source, *args, original=original, i=i, **kwargs):
            captured[i, "source"] = source.clone()
            out = original(source, *args, **kwargs)
            for name in ("query_low", "selected", "attended"):
                value = out[-1][name]
                if value is not None:
                    captured[i, name] = value.clone()
            return out

        attn._run = probe
    return captured


def compare(first, current, pos):
    diff = {}
    for key, ref in first.items():
        a, b = ref.reshape(8, -1), current[key].reshape(8, -1)
        changed = (a != b).any(dim=1).nonzero().flatten().tolist()
        if not changed:
            continue
        detail = {"positions": [pos + j for j in changed]}
        if key[1] == "selected":
            j = changed[0]
            x, y = set(a[j].tolist()), set(b[j].tolist())
            detail.update(
                row=pos + j, removed=sorted(x - y)[:8], added=sorted(y - x)[:8]
            )
        diff[f"{key[0]}.{key[1]}"] = detail
    return diff


def benchmark(w, tables, pool, rt, coord, rank, pages, *, stable=False):
    saved = json.loads(Path("fixed-long.json").read_text())
    row = next(r for r in saved if r["topic"] == "dispatch" and r["arm"] == "target")
    fixed = row["prompt"] + row["ids"]
    checks = []
    with ExitStack() as stack:
        session = stack.enter_context(PreparationSession(device=D, autotune=False))
        arena = ScratchArena(D, overlap=False)
        prep = prepare(
            stack, w, tables, pool, rt, coord, 8, session, arena, pages=pages
        )
        arena.finalize()
        session.freeze()
        captured = observe(prep[2])
        if stable:
            from stable_index import StableIndex

            audit = StableIndex(D)
            stack.enter_context(audit.install())
        m, disk, dec, _ = capture(prep, rt, pool, 8)
        if stable:
            log("stable index", len(audit.samples), audit.status())
        log("taps", [(i, k, list(v.shape)) for (i, k), v in captured.items()])
        assert (20, "selected") in captured
        pool.clear_for_preparation()
        state = [pool.backing, *pool.pages.values()]
        backup = [torch.empty_like(v) for v in state]
        for pos in range(0, 800, 8):
            setmeta(m, pos, fixed[pos : pos + 8])
            history = dec.table_requests(m)
            disk.stage(prefetch=True)
            probe = pos in (
                128,
                400,
                480,
                496,
                504,
                512,
                520,
                528,
                552,
                568,
                576,
                592,
                616,
                648,
                656,
                680,
                736,
                784,
            )
            if probe:
                for dst, src in zip(backup, state, strict=True):
                    dst.copy_(src)
            for repeat in range(6 if probe else 1):
                if repeat:
                    for dst, src in zip(state, backup, strict=True):
                        dst.copy_(src)
                _, logits, aux, records = dec(m, prepublished_raw_history=history)
                if probe:
                    sample = {k: v.cpu() for k, v in captured.items()}
                    sample[40, "logits"] = logits.cpu()
                    sample[40, "feedback"] = aux.cpu()
                    if not repeat:
                        first = sample
                    else:
                        changes = compare(first, sample, pos)
                        checks.append(
                            dict(
                                pos=pos,
                                repeat=repeat,
                                changes=changes,
                                index=audit.status() if stable else None,
                            )
                        )
            dec.commit(m.lengths, records, m)
            if probe:
                log(
                    "replays",
                    pos,
                    sum(bool(c["changes"]) for c in checks[-5:]),
                    [next(iter(c["changes"]), None) for c in checks[-5:]],
                )
                Path("index-probe.json").write_text(json.dumps(checks))
        rt.check_health()
        log(
            "finished",
            rank,
            len(checks),
            [
                s
                for s in Path("/proc/self/status").read_text().splitlines()
                if s.startswith(("VmSwap:", "VmRSS:"))
            ],
        )
