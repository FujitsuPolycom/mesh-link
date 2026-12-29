"""Run fixed-budget, temperature-one tests on one load of the TP3 target."""

from pathlib import Path
import json
import torch
import torch.distributed as dist

from branch_lab import trial
from draft_cases import prompts
from hf_history import validate_selection
from horizon import ARMS, HEADER, REPLY, unpack
from long_lab import memory
from long_policy import RollingNoise
from proposal import Remote, receive
from target import D, log


class Peer(Remote):
    def offer(self, pos, kv, anchor, winner, *, prefix=False):
        count = len(kv)
        if (
            not 1 <= count <= (128 if prefix else 16)
            or kv.shape != (count, 1536)
            or kv.dtype != torch.bfloat16
        ):
            raise ValueError("invalid feedback")
        self.seq += 1
        words = torch.zeros(20, dtype=torch.float32)
        if self.rank == 0:
            self.link.sendall(
                HEADER.pack(
                    self.seq,
                    pos,
                    count,
                    anchor,
                    self.seed if prefix else 0,
                    ARMS.index(self.arm),
                    winner,
                )
                + kv.contiguous().view(torch.uint8).cpu().numpy().tobytes()
            )
            words.copy_(torch.tensor(REPLY.unpack(receive(self.link, REPLY.size))))
        reply = self.channel.gather(words)[0].long().tolist()
        self.rows, paths = unpack(reply, self.seq, anchor)
        return [path[1:] for path in paths]


class EarlyPeer(Remote):
    rows = 8
    prefetch = True

    def offer(self, pos, kv, anchor, winner, *, prefix=False):
        from early import propose

        self.late = not prefix
        ids, scores = self.request(
            pos, kv, anchor, branches=True, confidence=True, prefix=prefix
        )
        self.journal.append((ids, scores))
        return [p[1:] for p in propose(self.arm, anchor, ids, scores)]


def run(graphs, pool, rank, channel, rt, tok, *, early=False):
    peer = EarlyPeer(rank) if early else Peer(rank)
    peer.channel = channel
    graphs["prefill"] = graphs[128]
    results = []
    ok = True
    try:
        peer.connect()
        dist.barrier()
        if early:
            from early import cases
        for i, (topic, text, limit) in enumerate(cases() if early else prompts()):
            prompt = tok.encode(text, add_special_tokens=False).ids
            peer.seed = 8180 + i
            arms = ["base", "second"] if early else list(ARMS)
            if i % 2:
                arms.reverse()
            order = [("target", 0)] + [
                (a, rep)
                for rep in range(2 if i else 1)
                for a in (arms if not rep else arms[::-1])
            ]
            for arm, rep in order:
                peer.arm = arm
                peer.journal = []
                stream = RollingNoise(peer.seed, D, rank, width=16)
                try:
                    r = trial(
                        graphs,
                        pool,
                        rank,
                        peer,
                        prompt,
                        limit,
                        "target" if arm == "target" else "horizon",
                        rt,
                        noise=stream,
                    )
                finally:
                    stream.close()
                r["prompt_checks"] = graphs[128].replay.finish(len(prompt))
                validate_selection(r)
                if early:
                    r["offers"] = peer.journal
                if arm == "target":
                    control = r["ids"]
                match = r["ids"] == control
                ok &= match
                diff = next(
                    (
                        j
                        for j, (x, y) in enumerate(zip(r["ids"], control, strict=True))
                        if x != y
                    ),
                    None,
                )
                r.update(
                    topic=topic,
                    variant=arm,
                    seed=peer.seed,
                    temperature=1.0,
                    rep=rep,
                    rss=memory(),
                    free=torch.cuda.mem_get_info()[0],
                    matched=match,
                    first_difference=diff,
                )
                results.append(r)
                Path("branch.tmp").write_text(json.dumps(results))
                Path("branch.tmp").replace("branch.json")
                log(
                    topic,
                    arm,
                    rep,
                    "rounds",
                    len(r["steps"]),
                    "same",
                    match,
                    diff,
                    round(r["tps"], 2),
                    r["rss"],
                    r["free"],
                )
    finally:
        peer.close()
    log("finished", peer.seq, memory())
    if not ok:
        raise RuntimeError("at least one variant changed target IDs")
