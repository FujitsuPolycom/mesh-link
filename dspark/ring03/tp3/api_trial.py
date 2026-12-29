"""One resident TP3 verifier, with draft state owned by rtx5090-host during each request."""

from dataclasses import replace
from pathlib import Path
import queue
import time
import torch
import torch.distributed as dist
from tokenizers.decoders import DecodeStream

from forward import setmeta
from hf_requests import API_CONTEXT, API_PREFILL
from lab_http import Service, TextBuffer
from long_lab import memory
from long_policy import RollingNoise
from proposal import Remote, consensus
from target import D, ROOT, log


class Cancelled(Exception):
    pass


class Output:
    def __init__(self, job, tok):
        self.job = job
        self.tok = tok
        self.decoder = DecodeStream(skip_special_tokens=False)
        self.buffer = TextBuffer(job.stops)
        self.count = 0
        self.finish = None
        if job.thinking:
            job.output.put("<think>")

    def push(self, ids):
        if self.job.cancelled.is_set():
            self.finish = "cancelled"
            return True
        for t in ids:
            self.count += 1
            eos = t == 1
            last = self.count == self.job.limit
            delta = "" if eos else (self.decoder.step(self.tok, int(t)) or "")
            text, stopped = self.buffer.add(delta, final=last or eos)
            if text:
                self.job.output.put(text)
            if eos or stopped or last:
                self.finish = "stop" if eos or stopped else "length"
                return True
        return False


def command(service, rank):
    job = None
    if not rank:
        if Path("stop-api").exists():
            header = [-1, 0, 0, 0]
        else:
            try:
                job = service.pending.get(timeout=3)
            except queue.Empty:
                pass
            header = [len(job.ids), job.limit, job.seed, job.temp] if job else [0] * 4
        packet = torch.tensor(header, dtype=torch.float64)
    else:
        packet = torch.empty(4, dtype=torch.float64)
    dist.broadcast(packet, src=0)
    n, limit, seed, temp = packet.tolist()
    n = int(n)
    if n <= 0:
        return n, None, None, None, None, None
    ids = (
        torch.tensor(job.ids, dtype=torch.int32)
        if not rank
        else torch.empty(n, dtype=torch.int32)
    )
    dist.broadcast(ids, src=0)
    return n, ids.tolist(), int(limit), int(seed), temp, job


def generate(
    graphs, pool, rank, peer, rt, tok, service, job, prompt, limit, seed, temp
):
    m, disk, dec, project = graphs[False]
    pre = graphs[API_PREFILL]
    output = Output(job, tok) if not rank else None
    noise = RollingNoise(seed, D, rank) if seed else None
    peer.seed = seed
    peer.prefetch = bool(seed)
    start_seq = peer.seq
    start = time.perf_counter()
    processed = rounds = 0

    def done(value):
        v = peer.channel.gather(torch.tensor([float(value)], dtype=torch.float32))
        return bool(v[0, 0])

    def stage(*, prefetch):
        nonlocal processed
        if not rank:
            service.state.update(phase="prefill", prefilled=processed)
        if done(not rank and (job.cancelled.is_set() or Path("stop-api").exists())):
            raise Cancelled
        pre.stage(prefetch=prefetch)
        processed = min(len(prompt), processed + API_PREFILL)

    def sample(logits, position):
        draws = None
        if noise is not None:
            draws = noise[position : position + len(logits)]
            if temp != 1:
                draws = draws * temp
        return consensus(logits, rank, peer.channel, draws)

    try:
        assert 0 < len(prompt) and 0 < limit and len(prompt) + limit <= API_CONTEXT
        pool.clear_for_preparation()
        if not rank:
            service.state.update(
                phase="prefill",
                prompt_tokens=len(prompt),
                prefilled=0,
                generated=0,
                rounds=0,
            )
        logits, feedback = replace(pre, stage=stage).run(prompt, draft=True)
        pos = len(prompt)
        first = sample(logits, pos - 1)
        if pool.region("engram_history")[1].tolist() != ([0] * 3 + prompt)[-3:]:
            raise RuntimeError("prompt state did not commit")
        ready = time.perf_counter()
        if not rank:
            service.state.update(phase="decode", prefilled=pos, generated=1)
        finished = done(not rank and output.push(first))
        anchor = first[0]
        generated = 1
        prefix = True
        if not finished:
            offset, kv = feedback.finish(pre.project)
        while not finished:
            # In the last seven positions there is no room for a full draft
            # backbone. Continue with a single live row of the same verifier.
            proposals = []
            if pos + 7 <= API_CONTEXT:
                candidates, _ = peer.request(
                    offset, kv, anchor, branches=True, confidence=True, prefix=prefix
                )
                proposals = candidates[: min(7, limit - generated - 1)]
            prefix = False
            path = [anchor, *proposals]
            setmeta(m, pos, path)
            raw = dec.table_requests(m)
            disk.stage(prefetch=True)
            _, logits, aux, records = dec(m, prepublished_raw_history=raw)
            choices = sample(logits, pos)
            count = 1
            for guess in proposals:
                if choices[count - 1] != guess:
                    break
                count += 1
            emitted = choices[:count]
            dec.commit(
                torch.tensor([count], device=D, dtype=m.lengths.dtype), records, m
            )
            if (
                pool.region("engram_history")[1].tolist()
                != (raw[0].tolist() + path[:count])[-3:]
            ):
                raise RuntimeError("decode state did not commit")
            rounds += 1
            generated += count
            offset = pos
            pos += count
            anchor = emitted[-1]
            if not rank:
                service.state.update(generated=generated, rounds=rounds)
                if Path("stop-api").exists():
                    job.cancelled.set()
            finished = done(not rank and output.push(emitted))
            if not finished and pos + 7 <= API_CONTEXT:
                kv = project(aux)[:count]
                if not torch.isfinite(kv).all():
                    raise RuntimeError("nonfinite projected feedback")
        rt.check_health()
        if not rank:
            return dict(
                tokens=output.count,
                finish=output.finish,
                rounds=rounds,
                exchanges=peer.seq - start_seq,
                ttft_s=round(ready - start, 4),
                decode_tps=round(
                    (output.count - 1) / max(time.perf_counter() - ready, 1e-6), 2
                ),
            )
    finally:
        if noise is not None:
            noise.close()


def run(graphs, pool, rank, channel, rt, tok):
    peer = Remote(rank)
    peer.channel = channel
    service = None
    try:
        peer.connect()
        dist.barrier()
        if not rank:
            service = Service(tok, ROOT)
            service.start()
        log("API ready", API_CONTEXT, API_PREFILL, memory(), torch.cuda.mem_get_info())
        while True:
            n, prompt, limit, seed, temp, job = command(service, rank)
            if n < 0:
                break
            if not n:
                continue
            try:
                result = generate(
                    graphs,
                    pool,
                    rank,
                    peer,
                    rt,
                    tok,
                    service,
                    job,
                    prompt,
                    limit,
                    seed,
                    temp,
                )
            except Cancelled:
                result = dict(tokens=0, finish="cancelled")
            except Exception:
                if not rank:
                    job.output.put({"error": True})
                raise
            log("request complete", n, peer.seq, memory(), torch.cuda.mem_get_info()[0])
            if not rank:
                service.state.update(
                    phase="idle",
                    last=result,
                    generated=result["tokens"],
                    completed=service.state["completed"] + 1,
                )
                service.gate.release()
                job.output.put(result)
            del job, prompt
    finally:
        if service is not None:
            service.close()
        peer.close()
