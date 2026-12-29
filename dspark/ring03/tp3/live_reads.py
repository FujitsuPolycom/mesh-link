"""Counterbalance sparse Engram read hints on fresh and repeated prompt histories."""

from pathlib import Path
import json
import torch
from target import log
from depths import trial

stories = [
    "At the tidal observatory, Nia discovered a violin covered in salt. Its label read",
    "The railway inspector walked into the greenhouse at midnight. Beneath a row of orchids",
    "An unmanned submarine surfaced in Lake Ontario towing a birthday balloon. The first witness",
    "The only bakery on the lunar equator opened at sunset. Inside, the new apprentice",
    "On a windswept plateau in Patagonia, a radio operator heard an avalanche speaking in rhyme. She",
    "The clock in the town square ran backwards whenever the bridge opened. One Tuesday evening",
    "An antique dealer found a weather forecast engraved inside a silver teapot. It predicted",
    "Beneath a basalt cliff, the field biologist found a door made of folded paper. When he",
]


def compare(graphs, pool, rank, peer, tok, rt):
    results = []

    def run(i, stage, pattern, depth="full"):
        prompt = tok.encode(
            "Continue the following short story.\n\n" + stories[i],
            add_special_tokens=False,
        ).ids
        rec = trial(
            graphs, pool, rank, peer, prompt, 48, depth, rt, hint_pattern=pattern
        )
        rec.update(topic=i, stage=stage, text=tok.decode(rec["ids"]))
        results.append(rec)
        log(
            i,
            stage,
            len(rec["steps"]),
            round(rec["decode_tps"], 2),
            repr(rec["text"][:40]),
        )
        Path("reads.tmp").write_text(json.dumps(results))
        Path("reads.tmp").replace("reads.json")

    # Exercise both captured shapes before measuring.
    for n in ("short", "full"):
        trial(
            graphs,
            pool,
            rank,
            peer,
            tok.encode(
                "The first ten powers of two, beginning with 1, are 1, 2, 4,",
                add_special_tokens=False,
            ).ids,
            12,
            n,
            rt,
        )
    for i in range(len(stories)):
        pattern = (False, True, True, False)
        if i % 2:
            pattern = tuple(not x for x in pattern)
        run(i, "first", pattern)
        run(i, "swapped", tuple(not x for x in pattern))
    for i in range(len(stories)):
        labels = ["unhinted", "hinted", "adaptive"]
        if i % 2:
            labels.reverse()
        for label in labels:
            run(
                i,
                label,
                (label != "unhinted",),
                "adaptive" if label == "adaptive" else "full",
            )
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
