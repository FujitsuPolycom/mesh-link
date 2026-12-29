"""Alternate two live C1 streams, then replay each feedback history in isolation."""

from pathlib import Path
import json
from tokenizers import Tokenizer
from target import ROOT, log
from proposal import Remote
from generate import stream


class Recorder(Remote):
    def __init__(self, rank):
        super().__init__(rank)
        self.history = []

    def request(self, pos, kv, anchor):
        ids = super().request(pos, kv, anchor)
        self.history.append((pos, kv.clone(), anchor, ids))
        return ids

    def check(self):
        # Replay verbatim GPU feedback to distinguish draft-state isolation from
        # the verifier's ability to correct a bad guess.
        for pos, kv, anchor, expected in self.history:
            got = super().request(pos, kv, anchor)
            if got != expected:
                raise RuntimeError(
                    f"draft replay mismatch at position {pos}: {got} vs {expected}"
                )


def exercise_pair(dec, pool, disk, m, projection, rank, rt):
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    prompts = [
        (
            "numbers",
            "Continue the sequence by spelling out the integers in English, with one number per line.\n1. one\n2. two\n3. three\n4. four\n",
            144,
        ),
        (
            "lookup",
            "Read the observations below and complete the last sentence.\nThe observation station is named Magnolia.\n"
            + "".join(
                f"Entry {i} reports clear skies above the valley.\n" for i in range(16)
            )
            + "The name of the observation station is",
            16,
        ),
    ]
    peers = [Recorder(rank), Recorder(rank)]
    pool.clear_for_preparation()
    active = {}
    output = {}
    for slot, (name, prompt, count) in enumerate(prompts, 1):
        ids = tok.encode(prompt, add_special_tokens=False).ids
        output[name] = {"prompt_ids": ids}
        active[name] = stream(
            dec,
            pool,
            disk,
            m,
            projection,
            rank,
            ids,
            count,
            peers[slot - 1],
            slot=slot,
            reset=False,
        )
    try:
        while active:
            for name, it in list(active.items()):
                try:
                    next(it)
                except StopIteration as done:
                    r = done.value
                    output[name].update(r, text=tok.decode(r["ids"]))
                    del active[name]
                    log("paired", name, repr(output[name]["text"][:85]))
        for i, peer in enumerate(peers):
            peer.check()
            name = prompts[i][0]
            output[name]["verified_frames"] = len(peer.history)
            log("exact draft replay", name, len(peer.history))
        rt.check_health()
        Path("pair.json").write_text(json.dumps(output, indent=2))
    finally:
        for peer in peers:
            peer.close()
