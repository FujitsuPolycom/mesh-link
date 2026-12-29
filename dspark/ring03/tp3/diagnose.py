"""Compare teacher-forced positions, history and rank agreement."""

from forward import setmeta
from target import log, ROOT
from proposal import consensus
import torch
from tokenizers import Tokenizer
import torch.distributed as dist


def probe(dec, pool, disk, m, rank):
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    text = "The first ten powers of two, beginning with 1, are 1, 2, 4, 8, 16, 32, 64, 128, 256, 512."
    ids = tok.encode(text, add_special_tokens=False).ids

    def run(tokens, chunk):
        pool.clear_for_preparation()
        correct = 0
        all = []
        for pos in range(0, len(tokens), chunk):
            row = tokens[pos : pos + chunk]
            setmeta(m, pos, row)
            history = dec.table_requests(m)
            disk.stage()
            h, logits, _, rec = dec(m, prepublished_raw_history=history)
            choices = consensus(logits, rank)[: len(row)]
            all += choices
            combined = [torch.empty_like(h.cpu()) for _ in range(3)]
            dist.all_gather(combined, h.cpu())
            diff = [
                (x.float() - combined[0].float()).abs().max().item() for x in combined
            ]
            if pos % 8 == 0:
                log(
                    "teacher",
                    pos,
                    history.tolist(),
                    row,
                    choices,
                    tok.decode(choices),
                    diff,
                )
                log(
                    "engram",
                    [
                        (t.hashes[0].tolist(), t.weights.float().abs().mean().item())
                        for t in disk.tables.inputs.values()
                    ],
                )
            dec.commit(m.lengths, rec, m)
        correct = sum(a == b for a, b in zip(tokens[1:], all))
        log("teacher done", chunk, correct, len(tokens) - 1, tok.decode(all))
        return all

    run(ids, 8)
    run(ids, 1)
    run([0] + ids, 8)
    run(
        tok.encode(
            "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome.",
            add_special_tokens=False,
        ).ids,
        8,
    )
