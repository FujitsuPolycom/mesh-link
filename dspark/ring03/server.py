"""RTX draft peer. DSpark uses a 128-position sliding window."""

from pathlib import Path
import socket
import os
import select
from contextlib import ExitStack
import struct
import time
import sys
import json
import torch
from draft import (
    D,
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


def readinto(conn, buf):
    while len(buf):
        n = conn.recv_into(buf)
        if not n:
            raise EOFError
        buf = buf[n:]


@torch.no_grad()
def main():
    resident = "--resident" in sys.argv
    width = 7 if "--seven" in sys.argv else 5
    tree = "--tree" in sys.argv
    coupled = "--coupled" in sys.argv
    sustained = "--long" in sys.argv
    if sustained:
        if not coupled:
            raise ValueError("long trials require the coupled protocol")
        from long_policy import RollingNoise
    if coupled:
        if not tree:
            raise ValueError("coupling requires the scored tree protocol")
        from tail_policy import noise_table, LIMIT, VOCAB

        perturb = torch.zeros((7, VOCAB), device=D, dtype=torch.float32)
        bank = None
    if tree and (
        width != 7 or any(k in sys.argv for k in ["--dual", "--soak", "--pair"])
    ):
        raise ValueError("branch trial requires seven candidates on one stream")
    soak = "--soak" in sys.argv
    pair = "--pair" in sys.argv or soak
    slots = 4 if soak else (2 if pair else 1)
    if pair and (width != 7 or "--dual" in sys.argv):
        raise ValueError("paired streams require seven-slot single-link mode")
    torch.manual_seed(1947)
    w = weights(Path("model").resolve())
    pool = ContinuationPool.allocate(w.config, slots + 1, 2, D, dspark=True)
    pool.clear_for_preparation()
    cm = metadata(0, 128, 13)
    dm = metadata(128, width, 13)
    if "--active-row" in sys.argv:
        if pair or width != 7:
            raise ValueError("single DSpark request required")
        cm.state_rows.fill_(1)
        dm.state_rows.fill_(1)
    kv = torch.zeros((128, 1536), device=D, dtype=torch.bfloat16)
    host = torch.empty_like(kv, device="cpu", pin_memory=True)
    view = memoryview(host.view(torch.uint8).numpy()).cast("B")
    with PreparationSession(device="cuda:0", autotune="--tune" in sys.argv) as sess:
        arena = ScratchArena(D, overlap=False)
        ctx = PreparedContext(
            w,
            torch.zeros(128, 15360, device=D, dtype=torch.bfloat16),
            cm,
            pool,
            session=sess,
            name="init",
            workspace=arena,
        )
        assert ctx.fused_commit
        scratch = DraftScratch.allocate(width, width, 1, D, experts=128, top_k=3)
        draft = PreparedDraft(
            w,
            scratch,
            dm,
            pool,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=sess,
            name="draft",
            workspace=arena,
        )
        if width == 5:
            future = metadata(128, 11, 13)
            wide = PreparedDraft(
                w,
                DraftScratch.allocate(11, 11, 1, D, experts=128, top_k=3),
                future,
                pool,
                runtime=None,
                vocabulary_runtime=None,
                coordinator=None,
                session=sess,
                name="extension",
                workspace=arena,
                logit_slice=(5, 11),
            )
        markov = PreparedMarkov(
            w,
            dm.token_ids[:1],
            runtime=None,
            coordinator=None,
            session=sess,
            name="markov",
        )
        arena.finalize()
        params = torch.tensor([0, 128, 13], device=D, dtype=torch.int64)
        hp = torch.empty_like(params, device="cpu", pin_memory=True)
        hpdata = hp.numpy()
        off = torch.arange(128, device=D)

        # The 11-position proposal uses the same anchor and context. Only
        # slots 5..10 are projected, conditioned on the last offered token.
        carry = torch.zeros(1, dtype=torch.int64, device=D)

        def run(extend=False, branches=False, confidence=False, later=False):
            begin, count, anchor = params.unbind()
            cm.positions.copy_(torch.where(off < count, off + begin, -1))
            cm.starts.copy_(begin)
            cm.lengths.copy_(count)
            active = future if extend else dm
            active.positions.copy_(off[: active.positions.numel()] + begin + count)
            active.starts.copy_(begin + count)
            active.token_ids[0].copy_(anchor)
            ctx._commit_kv_fused(
                kv, cm, cm.lengths, cm.positions, cm.positions, compute_slot=True
            )
            base = wide(future)[0] if extend else draft(dm)[0]
            prev = carry if extend else dm.token_ids[:1]
            result = []
            chances = []
            runners = []
            runner_scores = []
            for i in range(6 if extend else width):
                scores = base[i : i + 1].float() + markov(prev)
                if coupled and confidence:
                    scores = scores + perturb[i : i + 1]
                prev = scores.argmax(-1)
                if branches and i == 0:
                    # Keep normal argmax tie-breaking on the first path.
                    other = (
                        scores.scatter(1, prev[:, None], float("-inf"))
                        .topk(2, dim=-1)
                        .indices[0]
                    )
                if confidence:
                    probs = scores.softmax(-1)
                    chances.append(probs.gather(1, prev[:, None]).flatten())
                    if i == 0:
                        alternatives = probs[0, other]
                    if later and i in (1, 2):
                        runner = scores.scatter(1, prev[:, None], float("-inf")).argmax(
                            -1
                        )
                        runners.append(runner)
                        runner_scores.append(probs[0, runner])
                result.append(prev)
            if branches:
                for j in range(2):
                    alt = other[j : j + 1]
                    alt_scores = base[1:2].float() + markov(alt)
                    if coupled and confidence:
                        alt_scores = alt_scores + perturb[1:2]
                    nxt = alt_scores.argmax(-1)
                    if confidence and j == 0:
                        alt_next = (
                            alt_scores.softmax(-1).gather(1, nxt[:, None]).flatten()
                        )
                    result.extend((alt, nxt))
            if later:
                # The old third root's second token is never verified in a
                # 3/3/2 layout. Reuse that slot so 24 FP32 words suffice.
                return torch.cat(
                    [
                        *result[:10],
                        *runners,
                        *chances,
                        alternatives,
                        alt_next,
                        *runner_scores,
                    ]
                ).float()
            if confidence:
                return torch.cat([*result, *chances, alternatives, alt_next]).float()
            return torch.cat(result).int()

        kv.normal_()
        run()
        if tree:
            run(branches=True)
            run(branches=True, confidence=True)
            if sustained:
                run(branches=True, confidence=True, later=True)
        if width == 5:
            run(True)
        torch.cuda.synchronize()
        sess.freeze()
        ref = run().clone()
        repeated = run().clone()
        assert torch.equal(ref, repeated), (
            "changed eager IDs",
            ref.tolist(),
            repeated.tolist(),
        )
        graph, out = capture(run)
        assert torch.equal(ref, out), ("changed replay IDs", ref.tolist(), out.tolist())
        params.copy_(torch.tensor([128, 3, 719], device=D))
        kv.normal_()
        graph.replay()
        sample = out.clone()
        assert torch.equal(run(), sample)
        assert not torch.equal(sample, ref)
        if width == 5:
            carry.copy_(out[-1:])
            ref_ext = run(True).clone()
            future_graph, ext = capture(lambda: run(True))
            assert torch.equal(ref_ext, ext) and ext.numel() == 6
        if tree:
            check = run(branches=True).clone()
            branch_graph, branch_out = capture(lambda: run(branches=True))
            assert torch.equal(check, branch_out) and torch.equal(out, branch_out[:7])
            assert len(set(branch_out[[0, 7, 9]].tolist())) == 3
            scored_graph, scored = capture(lambda: run(branches=True, confidence=True))
            assert scored.numel() == 21 and torch.equal(branch_out, scored[:11].int())
            assert (
                torch.isfinite(scored).all()
                and ((scored[11:] >= 0) & (scored[11:] <= 1)).all()
            )
            if sustained:
                late_graph, late = capture(
                    lambda: run(branches=True, confidence=True, later=True)
                )
                assert late.numel() == 24 and torch.equal(late[:10], scored[:10])
                assert (
                    torch.equal(late[12:22], scored[11:])
                    and (late[10:12] != late[1:3]).all()
                )
        pool.clear_for_preparation()
        times = []
        dual = "--dual" in sys.argv
        filename = Path("route-steps.json" if dual else f"pipeline-{width}-steps.json")
        if pair:
            filename = Path("pair-steps.json")
        if tree:
            filename = Path("tree-steps.json")
        with ExitStack() as stack:
            listeners = {}
            clients = {}
            positions = {}
            streams = {}
            admitted = 0
            routes = {"192.0.2.10": "192.0.2.12"}
            if dual:
                routes["198.51.100.1"] = "198.51.100.2"
            for address, allowed in routes.items():
                listener = stack.enter_context(socket.socket())
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind((address, 29856 if width == 5 else 29858))
                listener.listen(slots)
                listeners[listener] = allowed
            print(
                "READY",
                ref.tolist(),
                sample.tolist(),
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
            if soak:
                journal = stack.enter_context(Path("draft.jsonl").open("x"))
                completed = 0
            previous = None
            msg = bytearray(16)
            while True:
                ready, _, _ = select.select(
                    list(listeners) + list(clients),
                    [],
                    [],
                    None if resident and clients else 900,
                )
                if not ready:
                    raise TimeoutError("inactive peer")
                conn = ready[0]
                if conn in listeners:
                    peer, addr = conn.accept()
                    stack.enter_context(peer)
                    if addr[0] != listeners[conn]:
                        raise ValueError(addr)
                    peer.settimeout(900)
                    peer.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    clients[peer] = 0
                    admitted += 1
                    streams[peer] = admitted if pair else 0
                    positions[peer] = None
                    if not pair or admitted == slots:
                        del listeners[conn]
                        conn.close()
                    continue
                seq = clients[conn]
                try:
                    readinto(conn, memoryview(msg))
                except EOFError:
                    del clients[conn]
                    if not clients:
                        break
                    continue
                sid, pos, packed, anchor = struct.unpack("<4i", msg)
                if not 0 <= packed < 1 << 28:
                    raise ValueError("invalid frame flags")
                prefetch, packed = divmod(packed, 1 << 27)
                seed, packed = divmod(packed, 2048)
                action, n = divmod(packed, 256)
                # The retained prompt suffix overwrites every live window
                # entry. Positions remain absolute for rotary and sampling.
                reset = sustained and action == 7
                if prefetch and not (reset and seed):
                    raise ValueError(
                        "sampling prefetch requires a seeded initialization"
                    )
                if reset and (pos < 0 or (pos > 0 and n != 128)):
                    raise ValueError("incomplete prompt suffix")
                if seed and (not coupled or (pos != 0 and not reset)):
                    raise ValueError("unexpected seed")
                if coupled and (pos == 0 or reset):
                    if sustained and bank is not None:
                        bank.close()
                    bank = (
                        (
                            RollingNoise(seed, D, device_prefetch=bool(prefetch))
                            if sustained
                            else noise_table(seed, D)
                        )
                        if seed
                        else None
                    )
                    perturb.zero_()
                if action not in (
                    (0, 5, 6, 7)
                    if sustained
                    else (0, 4, 5)
                    if tree
                    else ((0, 1, 2, 3) if width == 5 else (0, 3))
                ):
                    raise ValueError("invalid action")
                if action == 2:
                    readinto(conn, memoryview(msg)[:4])
                    tail = struct.unpack_from("<i", msg)[0]
                    if not 0 <= tail < 129280:
                        raise ValueError("invalid carry")
                assert (
                    sid == seq + 1
                    and 1 <= n <= 128
                    and 0 <= pos < (1048576 if resident else 262144)
                    and 0 <= anchor < 129280
                )
                expected = positions[conn]
                if pair:
                    cm.state_rows.fill_(streams[conn])
                    dm.state_rows.fill_(streams[conn])
                if not pair and previous is not conn:
                    if pos != 0 and n != 128:
                        raise ValueError("mid-request route change")
                    previous = conn
                assert pos == 0 or n == 128 or pos == expected, (pos, n, expected)
                readinto(conn, view[: n * 3072])
                start = time.perf_counter_ns()
                hpdata[:] = pos, n, anchor
                params.copy_(hp, non_blocking=True)
                kv[:n].copy_(host[:n], non_blocking=True)
                refill = False
                if action in (5, 6, 7):
                    if coupled and bank is not None:
                        if not sustained and pos + n + 7 > LIMIT:
                            raise ValueError("out of noise table")
                        refill = sustained and (
                            bank.end is None or pos + n + 7 > bank.end
                        )
                        perturb.copy_(bank[pos + n : pos + n + 7])
                    if action == 6:
                        late_graph.replay()
                        values = late.tolist()
                        ids = [int(x) for x in values[:12]]
                        conn.sendall(struct.pack("<13i12f", sid, *ids, *values[12:]))
                    else:
                        scored_graph.replay()
                        values = scored.tolist()
                        ids = [int(x) for x in values[:11]]
                        conn.sendall(struct.pack("<12i10f", sid, *ids, *values[11:]))
                elif action == 4:
                    branch_graph.replay()
                    ids = branch_out.tolist()
                    conn.sendall(struct.pack("<12i", sid, *ids))
                elif action != 2:
                    graph.replay()
                    ids = out.tolist()
                    conn.sendall(struct.pack(f"<{width + 1}i", sid, *ids))
                else:
                    ids = []
                elapsed = time.perf_counter_ns() - start
                ahead_ns = 0
                if action in (1, 2):
                    if action == 2:
                        carry.fill_(tail)
                    else:
                        carry.copy_(out[-1:])
                    future_graph.replay()
                    conn.sendall(struct.pack("<7i", sid, *ext.tolist()))
                    ahead_ns = time.perf_counter_ns() - start - elapsed
                if resident:
                    positions[conn] = pos + n
                    clients[conn] = sid
                    continue
                times.append(
                    [sid, pos, n, elapsed, action, ahead_ns]
                    + (
                        [int(bank is not None and bank.device_prefetch), int(refill)]
                        if sustained
                        else []
                    )
                    + ([conn.getsockname()[0]] if dual else [])
                    + ([streams[conn]] if pair else [])
                )
                if soak:
                    completed += 1
                    journal.write(json.dumps(times.pop()) + "\n")
                    if completed % 64 == 0 or pos == 0:
                        journal.flush()
                        if completed % 1024 == 0:
                            os.fsync(journal.fileno())
                    if completed % 1000 == 0:
                        print(
                            "updates",
                            completed,
                            "allocated",
                            torch.cuda.memory_allocated(),
                            flush=True,
                        )
                elif pos == 0 or n == 128 or sid % 100 == 0:
                    print("step", sid, pos, n, ids, elapsed / 1e6, flush=True)
                    filename.write_text(json.dumps(times))
                positions[conn] = pos + n
                clients[conn] = sid
        if sustained and bank is not None:
            bank.close()
        if not soak and not resident:
            filename.write_text(json.dumps(times))
        print("closed", completed if soak else len(times), flush=True)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
