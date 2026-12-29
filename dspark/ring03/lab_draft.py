"""vLLM general plugin for a single greedy request in an isolated TP4 lab."""

import os
import socket
import struct
import time
from pathlib import Path


def register():
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    if getattr(DSparkSpeculator, "_mesh_registered", False):
        return
    original = DSparkSpeculator.propose

    def propose(self, *args, **kwargs):
        if (
            kwargs.get("dummy_run")
            or kwargs.get("is_profile")
            or not Path("/lab/remote").exists()
        ):
            return original(self, *args, **kwargs)
        return offload(self, *args, **kwargs)

    DSparkSpeculator.propose = propose
    DSparkSpeculator._mesh_registered = True
    print("MESH plugin ready", os.environ.get("MESH_RANK"), flush=True)


def offload(
    self,
    input_batch,
    attn_metadata,
    slot_mappings,
    last_hidden_states,
    aux_hidden_states,
    num_sampled,
    num_rejected,
    last_sampled,
    next_prefill_tokens,
    temperature,
    seeds,
    **kwargs,
):
    import torch
    from vllm.distributed import tensor_model_parallel_all_reduce

    width = self.num_speculative_steps
    if input_batch.num_reqs != 1 or width not in (5, 7) or not self.sample_from_anchor:
        raise RuntimeError("only C1 five- or seven-slot DSpark is supported")
    if kwargs.get("context_kv_is_restored") or self.enable_adaptive_verification:
        raise RuntimeError("requires fresh context and fixed verification width")
    rank = int(os.environ["MESH_RANK"])
    packet = torch.zeros(16, dtype=torch.bfloat16, device=self.device)
    # The loaded b12x main projection gathers TP columns even when the
    # checkpoint declares a replicated layer. Every rank must enter it.
    rows = input_batch.num_tokens
    slot = input_batch.idx_mapping[:1].long()
    pos = input_batch.positions[:rows]
    meta = torch.cat(
        (
            pos[:1].long(),
            num_rejected[:1].long(),
            num_sampled[:1].long(),
            last_sampled.view(-1)[slot].long(),
            (temperature.view(-1)[slot] != 0).long(),
        )
    )
    first, rejected, sampled, anchor, random = meta.tolist()
    n = rows - rejected
    if not 0 < n <= 8192 or random or sampled < 1 or not 0 <= anchor < 129280:
        raise RuntimeError(
            f"unsupported query {first=} {rows=} {n=} {sampled=} {random=}"
        )
    start = max(n - 128, 0)
    streamed = getattr(self.model, "is_streamed_context_states", None)
    if streamed and streamed(aux_hidden_states):
        main = aux_hidden_states[0][start:n]
    else:
        assert len(aux_hidden_states) == 3
        main = self.model.combine_hidden_states(
            torch.cat([h[start:n] for h in aux_hidden_states], -1)
        )
    mode = Path("/lab/remote").read_text().strip()
    direct = mode == "direct"
    if rank == (0 if direct else 1):
        parts = [project(main) for project in self.model.model._context_kv_projections]
        kv = torch.cat(parts, -1).contiguous()
        assert kv.shape == (n - start, 1536) and kv.dtype == torch.bfloat16
        if not hasattr(self, "mesh_link"):
            sock = socket.create_connection(
                (
                    "198.51.100.1" if direct else "192.0.2.10",
                    29856 if width == 5 else 29858,
                ),
                timeout=10,
            )
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.mesh_link = sock
            self.mesh_seq = 0
        ahead = width == 5 and mode in ("ahead", "adaptive")
        if first == 0:
            self.mesh_streak = 0
        else:
            self.mesh_streak = getattr(self, "mesh_streak", 0) + 1 if n == 6 else 0
        predict = ahead and (mode == "ahead" or self.mesh_streak >= 2)
        tokens = None
        if getattr(self, "mesh_pending", None) is not None:
            prior = receive(self.mesh_link, self.mesh_seq, 6)
            if can_reuse(
                first, n, rejected, sampled, anchor, self.mesh_pending, prior[0], ahead
            ):
                tokens = prior[1:]
            self.mesh_pending = None
        self.mesh_seq += 1
        seq = self.mesh_seq
        # For a hit, only send the state update and the last selected token.
        # No foreground reply is needed. The next guess arrives during verification.
        kind = 2 if tokens is not None else (1 if predict else 0)
        if mode == "fast":
            kind = 3
        head = struct.pack("<4i", seq, first + start, n - start + 256 * kind, anchor)
        if kind == 2:
            head += struct.pack("<i", tokens[-1])
        stamp = time.perf_counter_ns()
        if mode in ("direct", "remote"):
            self.mesh_link.sendall(head + kv.view(torch.uint8).cpu().numpy().tobytes())
        else:
            if not hasattr(self, "mesh_buffer"):
                self.mesh_buffer = torch.empty(
                    128 * 3072 + 20, dtype=torch.uint8, pin_memory=True
                )
                self.mesh_view = memoryview(self.mesh_buffer.numpy())
            k = len(head)
            self.mesh_view[:k] = head
            self.mesh_buffer[k : k + kv.nbytes].copy_(kv.view(torch.uint8).view(-1))
            self.mesh_link.sendall(self.mesh_view[: k + kv.nbytes])
        if kind in (1, 2):
            self.mesh_pending = first + n
        if tokens is None:
            tokens = receive(self.mesh_link, seq, width)
        elapsed = time.perf_counter_ns() - stamp
        if not hasattr(self, "mesh_times"):
            self.mesh_times = []
        self.mesh_times.append((seq, mode, first, n, kind, elapsed))
        if first == 0 or seq % 100 == 0:
            with open("/run/sparkring/stats/mesh.csv", "a") as f:
                for row in self.mesh_times:
                    print(*row, sep=",", file=f)
            self.mesh_times.clear()
        fields = pack_ids(tokens)
        packet[: 2 * width].copy_(torch.tensor(fields, dtype=torch.bfloat16))
        if seq < 4 or seq % 100 == 0:
            print("MESH reply", seq, first, n, tokens, flush=True)
    out = tensor_model_parallel_all_reduce(packet)[: 2 * width].int().view(width, 2)
    self.draft_tokens[0].copy_(out[:, 0] + 256 * (out[:, 1] + 252))
    return self.draft_tokens[:1]


def receive(sock, sequence, count):
    size = 4 * (count + 1)
    data = bytearray()
    while len(data) < size:
        part = sock.recv(size - len(data))
        if not part:
            raise EOFError("draft peer closed during reply")
        data.extend(part)
    seq, *tokens = struct.unpack(f"<{count + 1}i", data)
    if seq != sequence or not all(0 <= t < 129280 for t in tokens):
        raise ValueError("invalid draft sequence or token")
    return tokens


def can_reuse(first, n, rejected, sampled, anchor, pending, predicted, enabled):
    # C1 fixed-width verification. All five earlier candidates must have
    # survived, and the bonus token must agree with the predicted sixth.
    return (
        enabled
        and first > 0
        and first == pending
        and n == 6
        and rejected == 0
        and sampled == 6
        and anchor == predicted
    )


def pack_ids(tokens):
    # [0,129279] needs 17 bits. Offset the upper part into [-252,252].
    # Every integer in both channels round-trips through BF16.
    if not all(0 <= t < 129280 for t in tokens):
        raise ValueError("token outside DeepSeek vocabulary")
    return [v for t in tokens for v in (t & 255, (t >> 8) - 252)]
