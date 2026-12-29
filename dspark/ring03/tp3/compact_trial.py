"""Compare the same confidence decisions, with and without duplicated anchor rows."""

from pathlib import Path
import json
import torch
from tokenizers import Tokenizer
from target import ROOT, log
from branch_lab import trial
from proposal import Remote
from fresh_prompts import TASKS


def execute(graphs, pool, rank, rt):
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    peer = Remote(rank)
    rows = []

    def case(topic, prompt, count, mode, rep):
        ids = tok.encode(prompt, add_special_tokens=False).ids
        rec = trial(graphs, pool, rank, peer, ids, count, mode, rt)
        rec.update(topic=topic, rep=rep, text=tok.decode(rec["ids"]))
        rows.append(rec)
        log(
            topic,
            mode,
            rep,
            len(rec["steps"]),
            sum(x["winner"] > 0 for x in rec["steps"]),
            round(rec["tps"], 2),
            repr(rec["text"][:54]),
        )
        Path("branch.tmp").write_text(json.dumps(rows))
        Path("branch.tmp").replace("branch.json")

    try:
        for name, text, n in [
            (
                "powers",
                "The first ten powers of two, beginning with 1, are 1, 2, 4,",
                32,
            ),
            (
                "wrap",
                "Read the observations below and complete the last sentence.\nThe observation station is named Magnolia.\n"
                + "".join(
                    f"Entry {i} reports clear skies above the valley.\n"
                    for i in range(16)
                )
                + "The name of the observation station is",
                24,
            ),
        ]:
            for mode in ("linear", "always_shared"):
                case(name, text, n, mode, -1)
            if rows[-1]["ids"] != rows[-2]["ids"]:
                log("WARNING: control divergence", name)
        for rep in range(2):
            for i, (topic, text) in enumerate(TASKS):
                modes = ["linear", "confidence", "shared"]
                if (i + rep) % 2:
                    modes.reverse()
                for mode in modes:
                    case(topic, text, 64, mode, rep)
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
    finally:
        peer.close()
