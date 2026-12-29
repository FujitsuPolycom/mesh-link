"""Run the DeepSeek DSpark backbone on rtx5090-host while the GB10s verify a block."""

import json
from pathlib import Path
import socket
import sys
import time

import torch
from draft import (
    D,
    V,
    weights,
    metadata,
    capture,
    PreparationSession,
    ContinuationPool,
    ScratchArena,
    PreparedContext,
    PreparedDraft,
    DraftScratch,
)
from hyperflare_recipes.components.dspark import PreparedMarkov
from horizon import ARMS, HEADER, boundaries, layout, pack
from long_policy import RollingNoise
from server import readinto


def prepare(w, pool, sess):
    arena = ScratchArena(D, overlap=False)
    cm = metadata(0, 128, 13)
    cm.state_rows.fill_(1)
    ctx = PreparedContext(
        w,
        torch.zeros(128, 15360, device=D, dtype=torch.bfloat16),
        cm,
        pool,
        session=sess,
        name="context",
        workspace=arena,
    )
    assert ctx.fused_commit
    params = torch.tensor([0, 128, 13], device=D, dtype=torch.int64)
    kv = torch.zeros((128, 1536), device=D, dtype=torch.bfloat16)
    off = torch.arange(128, device=D)
    inputs = torch.full((15,), 128799, device=D, dtype=torch.int64)
    inputs[0] = 13
    logits = torch.zeros((15, V), device=D, dtype=torch.bfloat16)
    noise = torch.zeros((15, V), device=D, dtype=torch.float32)
    ops = {}
    for k in (7, 15):
        m = metadata(128, k, 13)
        m.state_rows.fill_(1)
        op = PreparedDraft(
            w,
            DraftScratch.allocate(k, k, 1, D, experts=128, top_k=3),
            m,
            pool,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=sess,
            name=f"body{k}",
            workspace=arena,
        )
        ops[k] = m, op
    markov = PreparedMarkov(
        w, params[2:], runtime=None, coordinator=None, session=sess, name="markov"
    )
    arena.finalize()

    def commit():
        begin, count, _ = params.unbind()
        cm.positions.copy_(torch.where(off < count, off + begin, -1))
        cm.starts.copy_(begin)
        cm.lengths.copy_(count)
        ctx._commit_kv_fused(
            kv, cm, cm.lengths, cm.positions, cm.positions, compute_slot=True
        )

    def body(k):
        m, op = ops[k]
        m.starts.copy_(params[0] + params[1])
        m.positions.copy_(off[:k] + m.starts)
        m.token_ids.copy_(inputs[:k])
        return op(m)[0]

    def head(k):
        ids, probs = [], []
        prev = params[2:]
        for i in range(k):
            scores = logits[i : i + 1].float() + markov(prev) + noise[i : i + 1]
            prev = scores.argmax(-1)
            p = scores.softmax(-1)
            ids.append(prev)
            probs.append(p.gather(1, prev[:, None]).flatten())
            if i == 0:
                other = (
                    scores.scatter(1, prev[:, None], -torch.inf).topk(2, -1).indices[0]
                )
                alt_probs = p[0, other]
        alt = logits[1:2].float() + markov(other[:1]) + noise[1:2]
        nxt = alt.argmax(-1)
        prob = alt.softmax(-1).gather(1, nxt[:, None]).flatten()
        return torch.cat(
            [*ids, other[:1], nxt, other[1:], *probs, alt_probs, prob]
        ).float()

    kv.normal_()
    commit()
    for k in ops:
        logits[:k].copy_(body(k))
        head(k)
    torch.cuda.synchronize()
    sess.freeze()
    commit_graph, _ = capture(commit)
    bodies, heads = {}, {}
    for k in ops:
        expected = body(k).clone()
        bodies[k] = capture(lambda: body(k))
        if not torch.equal(expected, bodies[k][1]):
            raise RuntimeError("backbone capture changed logits")
        logits[:k].copy_(expected)
        check = head(k).clone()
        heads[k] = capture(lambda: head(k))
        if not torch.equal(check, heads[k][1]):
            raise RuntimeError("Markov capture changed proposals")
    pool.clear_for_preparation()
    return (
        params,
        kv,
        inputs,
        logits,
        noise,
        commit_graph,
        bodies,
        heads,
        (ctx, arena, ops, markov, cm, off),
    )


def memory():
    return {
        s.split(":")[0]: int(s.split()[1])
        for s in Path("/proc/self/status").read_text().splitlines()
        if s.startswith(("VmRSS:", "VmSwap:"))
    }


def serve(conn, state):
    params, kv, inputs, logits, noise, commit, bodies, heads, owners = state
    host = torch.empty_like(kv, device="cpu", pin_memory=True)
    view = memoryview(host.view(torch.uint8).numpy()).cast("B")
    hp = torch.empty_like(params, device="cpu", pin_memory=True)
    header = bytearray(HEADER.size)
    pending = torch.empty((3, 9, 7, V), device=D, dtype=torch.bfloat16)
    log = []
    seq, expected, bank, active = 0, None, None, None
    available = set()
    paths = []
    try:
        while True:
            try:
                readinto(conn, memoryview(header))
            except EOFError:
                break
            sid, pos, count, anchor, seed, mode, winner = HEADER.unpack(header)
            if (
                sid != seq + 1
                or not 0 <= mode < len(ARMS)
                or not 0 <= anchor < V
                or not 0 <= pos < 2048
                or not 1 <= count <= 128
            ):
                raise ValueError("invalid request header")
            arm = ARMS[mode]
            if seed:
                if (pos and count != 128) or winner:
                    raise ValueError("incomplete prompt suffix")
                if bank is not None:
                    bank.close()
                bank = RollingNoise(seed, D, device_prefetch=True, width=16)
                active = arm
                available.clear()
                paths = []
            elif (
                arm != active
                or pos != expected
                or not 0 <= winner < len(paths)
                or count > len(paths[winner])
                or (winner and count == 1)
            ):
                raise ValueError("stale verification decision")
            seq = sid
            readinto(conn, view[: count * 3072])
            start = time.perf_counter_ns()
            hp.numpy()[:] = pos, count, anchor
            params.copy_(hp, non_blocking=True)
            kv[:count].copy_(host[:count], non_blocking=True)
            commit.replay()
            k = 7 if arm in ("base", "overlap", "guarded") else 15
            stop = pos + count
            noise[:k].copy_(bank[stop : stop + k])
            hit = (winner, count) in available
            if hit:
                logits[:7].copy_(pending[winner, count])
            else:
                inputs.fill_(128799)
                inputs[0].copy_(params[2])
                bodies[k][0].replay()
                logits[:k].copy_(bodies[k][1])
            heads[k][0].replay()
            values = heads[k][1].tolist()
            rows, paths = layout(arm, anchor, values)
            conn.sendall(pack(sid, rows, paths))
            sent = time.perf_counter_ns()
            available.clear()
            if arm in ("overlap", "guarded"):
                # The mask at offset n is the unknown correction or bonus. Only
                # the Markov head sees that token once verification returns.
                for key, prefix in boundaries(paths):
                    j, n = key
                    if arm == "guarded" and n != 1:
                        continue
                    inputs.fill_(128799)
                    inputs[:n].copy_(torch.tensor(prefix, device=D))
                    bodies[15][0].replay()
                    pending[j, n].copy_(bodies[15][1][n : n + 7])
                    available.add(key)
                torch.cuda.synchronize()
            end = time.perf_counter_ns()
            expected = stop
            log.append(
                dict(
                    seq=sid,
                    pos=pos,
                    count=count,
                    anchor=anchor,
                    seed=seed,
                    arm=arm,
                    winner=winner,
                    rows=rows,
                    paths=paths,
                    reply_ns=sent - start,
                    background_ns=end - sent,
                    hit=hit,
                    prepared=len(available),
                    values=values,
                )
            )
            if seed or sid % 250 == 0:
                print("step", sid, arm, memory(), flush=True)
    finally:
        if bank is not None:
            bank.close()
        Path("tree-steps.json").write_text(json.dumps(log))
        print("closed", len(log), memory(), flush=True)


@torch.no_grad()
def main():
    torch.manual_seed(1947)
    w = weights(Path("model").resolve())
    pool = ContinuationPool.allocate(w.config, 2, 2, D, dspark=True)
    pool.clear_for_preparation()
    with PreparationSession(device="cuda:0", autotune="--tune" in sys.argv) as sess:
        state = prepare(w, pool, sess)
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("192.0.2.10", 29858))
            listener.listen(1)
            listener.settimeout(900)
            print("READY", torch.cuda.max_memory_allocated(), memory(), flush=True)
            conn, addr = listener.accept()
        with conn:
            if addr[0] != "192.0.2.12":
                raise ValueError("unexpected sender")
            conn.settimeout(900)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            serve(conn, state)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
