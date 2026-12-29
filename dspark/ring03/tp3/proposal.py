"""Greedy C1 verification and the projected-BF16 DSpark RPC."""

import socket
import time
import struct
import torch
import torch.distributed as dist
from hyperflare_recipes.components.linear import QuantizedProjection
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm


class Projection:
    def __init__(self, w, session, arena, n):
        device = w.head.device

        def buf(cols):
            return torch.empty((n, cols), device=device, dtype=torch.bfloat16)

        source, projected, main, kv = map(buf, (15360, 5120, 5120, 1536))

        def linear(x, weight, y, name):
            return QuantizedProjection(
                x,
                weight,
                y,
                session=session,
                name=name,
                workspace=arena,
                activation_mode="auto",
            ).functional(session=session)

        self.combine = linear(
            source, w.draft.main_projection, projected, f"feedback{n}.main"
        )
        self.norm = PreparedRMSNorm(
            projected,
            w.draft.main_norm,
            main,
            eps=w.config.text["rms_norm_eps"],
            session=session,
            name=f"feedback{n}.norm",
        ).functional()
        self.project = linear(main, w.draft.context_kv, kv, f"feedback{n}.kv")

    def __call__(self, aux):
        return self.project(self.norm(self.combine(aux)))


def receive(sock, n):
    buf = bytearray()
    while len(buf) < n:
        block = sock.recv(n - len(buf))
        if not block:
            raise EOFError("draft peer closed")
        buf.extend(block)
    return buf


def consensus(logits, rank, channel=None, noise=None):
    # Reduce the top pair from each vocabulary partition, ignoring padded columns.
    assert logits.shape in (
        (1, 43136),
        (4, 43136),
        (8, 43136),
        (12, 43136),
        (16, 43136),
    ), logits.shape
    start = rank * 43136
    scores = logits[:, : min(43136, 129280 - start)].float()
    if noise is not None:
        if noise.shape != scores.shape:
            raise ValueError("sampling noise must match real vocabulary columns")
        scores = scores + noise
    values, local = scores.max(dim=1)
    pair = torch.stack((values, (local + start).float()))
    if channel is None:
        assert torch.isfinite(values).all()
        packet = pair.cpu()
        packets = [torch.empty_like(packet) for _ in range(3)]
        dist.all_gather(packets, packet)
        scores, ids = torch.stack(packets, dim=1)
    else:
        gathered = channel.gather(pair).reshape(3, 2, -1)
        scores, ids = gathered.unbind(dim=1)
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite target score")
    return ids.gather(0, scores.argmax(dim=0, keepdim=True))[0].long().tolist()


def accept(choices, guesses):
    if len(choices) not in (4, 8) or len(guesses) != len(choices) - 1:
        raise ValueError("one anchor and a full block of guesses required")
    count = 0
    for target, candidate in zip(choices, guesses):
        if target != candidate:
            break
        count += 1
    return choices[: count + 1]


class Remote:
    def __init__(self, rank):
        self.rank = rank
        self.link = None
        self.seq = 0
        self.channel = None

    def connect(self):
        if self.rank or self.link is not None:
            return
        for retry in range(90):
            try:
                self.link = socket.create_connection(
                    ("192.0.2.10", 29858), timeout=30
                )
                break
            except ConnectionRefusedError:
                if retry == 89:
                    raise
                time.sleep(1)
        self.link.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def request(
        self, pos, kv, anchor, *, branches=False, confidence=False, prefix=False
    ):
        n = len(kv)
        if prefix and (
            not confidence
            or getattr(self, "late", False)
            or pos < 0
            or (pos and n != 128)
        ):
            raise ValueError("bad retained prefix")
        if (
            kv.shape != (n, 1536)
            or kv.dtype != torch.bfloat16
            or not 1 <= n <= (128 if prefix else 8)
        ):
            raise ValueError("invalid feedback")
        self.seq += 1
        if confidence and not branches:
            raise ValueError("scores require alternatives")
        late = confidence and getattr(self, "late", False)
        size = 12 if late else 11 if branches else 7
        reply = torch.zeros(
            24 if late else size + 10 if confidence else size,
            dtype=torch.float32 if confidence else torch.int64,
        )
        if self.rank == 0:
            self.connect()
            self.link.sendall(
                struct.pack(
                    "<4i",
                    self.seq,
                    pos,
                    n
                    + (
                        1792
                        if prefix
                        else 1536
                        if late
                        else 1280
                        if confidence
                        else 1024
                        if branches
                        else 0
                    )
                    + (2048 * getattr(self, "seed", 0) if pos == 0 or prefix else 0)
                    + ((1 << 27) if prefix and getattr(self, "prefetch", False) else 0),
                    anchor,
                )
                + kv.contiguous().view(torch.uint8).cpu().numpy().tobytes()
            )
            layout = "<13i12f" if late else "<12i10f" if confidence else f"<{size + 1}i"
            seq, *payload = struct.unpack(
                layout, receive(self.link, struct.calcsize(layout))
            )
            ids = payload[:size]
            if seq != self.seq or any(t < 0 or t >= 129280 for t in ids):
                raise ValueError("bad draft reply")
            reply.copy_(torch.tensor(payload, dtype=reply.dtype))
        if self.channel is None:
            dist.broadcast(reply, src=0)
        else:
            reply = self.channel.gather(reply)[0].to(reply.dtype)
        if confidence:
            return reply[:size].int().tolist(), reply[size:].tolist()
        return reply.tolist()

    def close(self):
        if self.link:
            self.link.close()
