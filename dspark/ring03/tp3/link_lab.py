"""Replace two per-step host collectives with small FP32 RoCE gathers in the lab."""

from contextlib import ExitStack
from pathlib import Path
import json
import torch
import torch.distributed as dist
from tokenizers import Tokenizer
from b12x.preparation import PreparationSession
from ignition.preparation.scratch import ScratchArena
from hyperflare_recipes.components.collectives import PreparedAllGather
from target import D, ROOT, log
from proposal import Remote
from depths import prepare, capture
from branch_lab import trial
from fresh_prompts import TASKS


class Channel:
    def __init__(self, rt, coord, session, words=24):
        self.words = words
        self.packet = torch.zeros((1, words), device=D, dtype=torch.float32)
        dst = torch.empty((1, 3 * words), device=D, dtype=torch.float32)
        self.op = PreparedAllGather(
            self.packet,
            dst,
            runtime=rt,
            coordinator=coord,
            session=session,
            name="lab.decisions",
        ).functional(session=session)

    def gather(self, data):
        n = data.numel()
        if not 0 < n <= self.words:
            raise ValueError("oversized control record")
        self.packet[0, :n].copy_(data.flatten())
        return self.op(self.packet).view(3, self.words)[:, :n].cpu()

    def test(self, rank):
        for n in (7, 21, 16, 24, 7, 16, self.words):
            x = torch.arange(n, dtype=torch.float32).mul_(0.03125).add_(rank)
            x[0] = 129279 - rank
            x[1] = -123.875 + rank
            ref = [torch.empty_like(x) for _ in range(3)]
            dist.all_gather(ref, x)
            got = self.gather(x.to(D) if n == 16 else x)
            assert torch.equal(got, torch.stack(ref))
        log("decision gather passed")


def benchmark(w, tables, pool, rt, coord, rank):
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    with ExitStack() as stack:
        sess = stack.enter_context(PreparationSession(device=D, autotune=False))
        arena = ScratchArena(D, overlap=False)
        channel = Channel(rt, coord, sess)
        prepared = {
            f: prepare(stack, w, tables, pool, rt, coord, 8, sess, arena, branches=f)
            for f in (False, True)
        }
        arena.finalize()
        sess.freeze()
        channel.test(rank)
        graphs = {key: capture(p, rt, pool, 8) for key, p in prepared.items()}
        peer = Remote(rank)
        peer.profile = True
        stack.callback(peer.close)
        rows = []

        def case(topic, text, n, mode, rep, fast):
            peer.channel = channel if fast else None
            rec = trial(
                graphs,
                pool,
                rank,
                peer,
                tok.encode(text, add_special_tokens=False).ids,
                n,
                mode,
                rt,
            )
            rec.update(
                topic=topic,
                rep=rep,
                link="roce" if fast else "gloo",
                text=tok.decode(rec["ids"]),
            )
            rows.append(rec)
            log(
                topic,
                mode,
                rec["link"],
                rep,
                len(rec["steps"]),
                round(rec["tps"], 2),
                repr(rec["text"][:36]),
            )
            Path("branch.tmp").write_text(json.dumps(rows))
            Path("branch.tmp").replace("branch.json")

        arms = [
            ("linear", False),
            ("confidence", False),
            ("confidence", True),
            ("linear", True),
        ]
        for mode, fast in arms:
            case(
                "powers",
                "The first ten powers of two, beginning with 1, are 1, 2, 4,",
                32,
                mode,
                -1,
                fast,
            )
        for rep in range(2):
            for i, (topic, text) in enumerate(TASKS):
                order = [(j + i) % 4 for j in (0, 1, 3, 2)]
                if rep:
                    order.reverse()
                for idx in order:
                    mode, fast = arms[idx]
                    case(topic, text, 64, mode, rep, fast)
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
