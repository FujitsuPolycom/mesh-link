"""Replay the recorded eight-row workload with remote, read-only early predictions."""

import json
from pathlib import Path
import time

import torch
import torch.distributed as dist

from hyperflare_recipes.recipes.deepseek41.decoder import _collapse_and_normalize
from branch_lab import copy_state, set_pair, set_paths
from forward import setmeta
from hf_history import validate_selection
from horizon import select
from lens_wire import ROWS, HIDDEN, HEADER, SIZE, LAYERS, FOCUS, SINGLE, offsets, read
from lens_report import hypotheses
from long_lab import memory
from long_policy import RollingNoise
from proposal import consensus, Remote
from target import D, log


class Tap:
    def __init__(self):
        self.host = torch.empty((ROWS, HIDDEN), dtype=torch.bfloat16, pin_memory=True)
        self.tag = torch.zeros(1, dtype=torch.int64, pin_memory=True)
        self.view = memoryview(self.host.view(torch.uint8).numpy()).cast("B")
        self.event = torch.cuda.Event(external=True, enable_timing=True)

    def publish(self, hidden, seq):
        assert hidden.shape == self.host.shape and hidden.dtype == self.host.dtype
        self.host.copy_(hidden, non_blocking=True)
        self.tag.copy_(seq, non_blocking=True)
        self.event.record()

    def ready(self, seq):
        # The graph reuses each event. Check the ordered device-to-host tag
        # as well so the previous replay cannot satisfy this round's wait.
        deadline = time.monotonic() + 5
        self.event.synchronize()
        while int(self.tag[0]) != seq:
            if time.monotonic() > deadline:
                raise RuntimeError("stale early-layer readout")
            time.sleep(0.00002)
        self.event.synchronize()


class Taps:
    def __init__(self, dec, w, *, focus=False):
        self.levels = SINGLE if focus == "single" else FOCUS if focus else LAYERS
        self.seq = torch.zeros(1, device=D, dtype=torch.int64)
        self.buffers = {i: Tap() for i in self.levels[:-1]}
        self.kind = {}
        self.begin = torch.cuda.Event(enable_timing=True)
        self.done = torch.cuda.Event(enable_timing=True)
        assert len(dec.layers) == 40
        for i, tap in self.buffers.items():
            layer = dec.layers[i]
            original = layer._run

            def wrap(incoming, mix, *args, i=i, tap=tap, original=original, **kw):
                # A deferred mHC residual materializes at the next layer's input.
                # The recipe uses this same handoff for DSpark feature capture.
                deferred = len(incoming) != 1
                handoff = kw.get("residual_handoff")
                if deferred and handoff is None:
                    handoff = []
                    kw["residual_handoff"] = handoff
                pre = mix.clone() if mix is not None else None
                if not deferred:
                    residual = incoming[0]
                else:
                    result = original(incoming, mix, *args, **kw)
                    (residual,) = handoff
                self.kind[i] = dict(deferred=deferred, mixer=pre is not None)
                if pre is None:
                    pre = torch.full((ROWS, 4), 0.25, device=D, dtype=torch.float32)
                assert residual.shape == (ROWS, 4, HIDDEN) and pre.shape == (ROWS, 4)
                hidden = _collapse_and_normalize(
                    residual, pre, w.norm, w.config.text["rms_norm_eps"]
                )
                tap.publish(hidden, self.seq)
                return result if deferred else original(incoming, mix, *args, **kw)

            layer._run = wrap

    def start(self, seq):
        self.seq.fill_(seq)
        self.begin.record()

    def read(self, conn, seq, final, paths):
        self.done.record()
        start = time.perf_counter()
        entries = []
        for i in self.levels:
            if i == 40:
                buf = memoryview(
                    final.contiguous().cpu().view(torch.uint8).numpy()
                ).cast("B")
            else:
                tap = self.buffers[i]
                tap.ready(seq)
                buf = tap.view
            before = time.perf_counter()
            sent_early = not self.done.query()
            conn.sendall(buf)
            (n,) = SIZE.unpack(read(conn, SIZE.size))
            if not 1 <= n <= 8192:
                raise ValueError("readout record too long")
            answer = json.loads(read(conn, n))
            end = time.perf_counter()
            early = not self.done.query()
            assert (answer["seq"], answer["layer"]) == (seq, i)
            timing = {}
            if self.levels == SINGLE and i == 38:
                picks = hypotheses(paths, answer["top"], answer["logp"])[:8]
                ready = time.perf_counter()
                ranked_early = not self.done.query()
                self.done.synchronize()
                timing = dict(
                    picks=picks,
                    ranked_early=ranked_early,
                    tail_wait_ms=(time.perf_counter() - ready) * 1000
                    if ranked_early
                    else 0,
                )
            entries.append(
                dict(
                    answer=answer,
                    sent_early=sent_early,
                    early=early,
                    exchange_ms=1000 * (end - before),
                    elapsed_ms=1000 * (end - start),
                    **timing,
                )
            )
        self.done.synchronize()
        for level, entry in zip(self.levels, entries, strict=True):
            entry["remaining_gpu_ms"] = (
                self.buffers[level].event.elapsed_time(self.done) if level != 40 else 0
            )
        return dict(
            entries=entries, gpu_ms=self.begin.elapsed_time(self.done), kind=self.kind
        )


def run(graphs, taps, pool, rank, channel, rt):
    records = json.loads(Path("fixed-lens.json").read_text())
    cases = [r for r in records if r["variant"] == "base" and r["rep"] == 0]
    assert [r["topic"] for r in cases] == ["warm", "prose", "code", "report", "repair"]
    peer = Remote(rank)
    results = []
    seq = 0
    try:
        peer.connect()
        dist.barrier()
        for saved in cases:
            assert saved["temperature"] == 1 and saved["matched"]
            pool.clear_for_preparation()
            pre = graphs[128]
            prompt = saved["prompt"]
            pos = len(prompt)
            logits, feedback = pre.run(prompt, draft=False)
            assert feedback is None
            checks = pre.replay.finish(pos)
            noise = RollingNoise(saved["seed"], D, rank, width=16)
            try:
                emitted = consensus(logits, rank, channel, noise[pos - 1 : pos])
                assert emitted == saved["ids"][:1]
                samples = []
                steps = []
                for t, step in enumerate(saved["steps"]):
                    paths = step["paths"]
                    assert step["position"] == pos and all(
                        p[0] == emitted[-1] for p in paths
                    )
                    sizes = [len(p) for p in paths]
                    live = len(offsets(sizes))
                    key = {1: False, 2: "pair", 3: True}[len(paths)]
                    m, disk, dec, _ = graphs[key]
                    for dst in range(2, len(paths) + 1):
                        copy_state(pool, 1, dst, 16)
                    if len(paths) == 1:
                        setmeta(m, pos, paths[0])
                    elif len(paths) == 2:
                        set_pair(m, pos, paths)
                    else:
                        set_paths(m, pos, paths)
                    raw = dec.table_requests(m)
                    disk.stage(prefetch=True)
                    draws = (
                        torch.cat([noise[pos : pos + size] for size in sizes])
                        if len(paths) > 1
                        else noise[pos : pos + 8]
                    )
                    seq += 1
                    if not rank:
                        peer.link.sendall(
                            HEADER.pack(
                                seq,
                                saved["seed"] if not t else 0,
                                pos,
                                *sizes,
                                *([0] * (3 - len(sizes))),
                            )
                        )
                        taps[key].start(seq)
                    hidden, logits, _, records = dec(m, prepublished_raw_history=raw)
                    observed = (
                        taps[key].read(peer.link, seq, hidden, paths)
                        if not rank
                        else None
                    )
                    samples.append(torch.cat(dec.selection_checks))
                    choices = consensus(logits, rank, channel, draws)
                    greedy = consensus(logits, rank, channel)
                    assert choices[:live] == step["choices"][:live], (
                        seq,
                        pos,
                        choices,
                        step["choices"],
                    )
                    winner, offset, answer = select(
                        paths, choices, len(saved["ids"]) - len(emitted)
                    )
                    assert (winner, answer) == (step["winner"], step["emitted"])
                    count = len(answer)
                    counts = [0] * len(paths)
                    counts[winner] = count
                    dec.commit(
                        torch.tensor(counts, device=D, dtype=m.lengths.dtype),
                        records,
                        m,
                    )
                    if winner:
                        copy_state(pool, winner + 1, 1, 16)
                    expected = (raw[winner].tolist() + paths[winner][:count])[-3:]
                    assert pool.region("engram_history")[1].tolist() == expected
                    steps.append(
                        dict(
                            seq=seq,
                            position=pos,
                            choices=choices[:live],
                            greedy=greedy[:live],
                            paths=paths,
                            winner=winner,
                            committed=count,
                            emitted=answer,
                            observed=observed,
                        )
                    )
                    emitted.extend(answer)
                    pos += count
            finally:
                noise.close()
            assert saved["ids"] == emitted
            a = torch.cat(samples)
            r = dict(
                topic=saved["topic"],
                seed=saved["seed"],
                prompt=prompt,
                ids=emitted,
                steps=steps,
                prompt_checks=checks,
                rss=memory(),
                free=torch.cuda.mem_get_info()[0],
                selection_checks=dict(
                    calls=len(samples),
                    active=int((a[:, 0] > 0).sum()),
                    invalid=int((a[:, 1] == 0).sum()),
                    score_changes=int((a[:, 2] == 0).sum()),
                    tied_rows=int(a[:, 3].sum()),
                ),
            )
            validate_selection(r)
            rt.check_health()
            results.append(r)
            Path("branch.tmp").write_text(json.dumps(results))
            Path("branch.tmp").replace("branch.json")
            log("readout", r["topic"], seq, "matched", len(emitted), memory())
        if not rank:
            peer.link.sendall(HEADER.pack(0, 0, 0, 0, 0, 0))
    finally:
        peer.close()
    log("finished", seq, memory())
