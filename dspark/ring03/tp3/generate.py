"""Drive one eight-token Hyperflare verifier for prompt chunks and greedy decode."""

from pathlib import Path
import json
import time
import torch
from tokenizers import Tokenizer
from proposal import Remote, accept, consensus
from target import D, W, ROOT, log
from forward import setmeta


def generate(*args, **kwargs):
    it = stream(*args, **kwargs)
    while True:
        try:
            next(it)
        except StopIteration as done:
            return done.value


def stream(
    dec,
    pool,
    disk,
    m,
    projection,
    rank,
    prompt,
    limit,
    peer=None,
    *,
    slot=1,
    reset=True,
):
    if reset:
        pool.clear_for_preparation()
    pos = 0

    def advance(inputs, checking):
        nonlocal pos
        setmeta(m, pos, inputs)
        m.state_rows.fill_(slot)
        if slot != 1:
            m.page_table.add_(4 * (slot - 1))
        history = dec.table_requests(m)
        assert m.state_rows.item() == slot
        disk.stage()
        hidden, logits, aux, records = dec(m, prepublished_raw_history=history)
        choices = consensus(logits, rank)
        if not checking:
            committed = len(inputs)
            answers = [choices[committed - 1]]
        elif peer is None:
            committed = 1
            answers = choices[:1]
        else:
            answers = accept(choices, inputs[1:])
            committed = len(answers)
        assert 1 <= committed <= len(inputs)
        counts = torch.tensor([committed], device=D, dtype=m.lengths.dtype)
        dec.commit(counts, records, m)
        want = (history[0].tolist() + inputs[:committed])[-3:]
        assert pool.region("engram_history")[slot].tolist() == want
        guesses = []
        if peer is not None:
            kv = projection(aux)[:committed]
            assert torch.isfinite(kv).all()
            guesses = peer.request(pos, kv, answers[-1])
        pos += committed
        return answers, guesses

    assert 0 < len(prompt) and len(prompt) + limit + 8 < 512
    for i in range(0, len(prompt), W):
        emitted, guesses = advance(prompt[i : i + W], False)
        yield pos
    first = emitted[0]
    steps = []
    while len(emitted) < limit:
        anchor = emitted[-1]
        offered = guesses
        answers, guesses = advance([anchor] + offered, True)
        steps.append(
            dict(
                position=pos - len(answers),
                anchor=anchor,
                offered=offered,
                accepted=len(answers) - 1,
                emitted=answers,
            )
        )
        emitted.extend(answers)
        yield pos
        if len(steps) < 4 or len(steps) % 8 == 0:
            log("verify" if peer else "control", len(steps), len(emitted), answers)
    return dict(first=first, ids=emitted[:limit], steps=steps)


def exercise(dec, pool, disk, m, projection, rank):
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    prompt = "The first ten powers of two, beginning with 1, are 1, 2, 4,"
    ids = tok.encode(prompt, add_special_tokens=False).ids
    log("prompt", ids)
    peer = Remote(rank)
    try:
        results = {}
        for name, link in [("remote", peer), ("target", None)]:
            start = time.monotonic()
            r = generate(dec, pool, disk, m, projection, rank, ids, 32, link)
            r.update(text=tok.decode(r["ids"]), seconds=time.monotonic() - start)
            results[name] = r
            log(name, r["text"], r["seconds"])
            Path("actual.json").write_text(
                json.dumps(dict(prompt=prompt, prompt_ids=ids, runs=results), indent=2)
            )
    finally:
        peer.close()


def suite(dec, pool, disk, m, projection, rank, rt):
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    cases = [
        ("powers", "The first ten powers of two, beginning with 1, are 1, 2, 4,", 32),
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
        ("restart", "The first ten powers of two, beginning with 1, are 1, 2, 4,", 32),
    ]
    peer = Remote(rank)
    suite_results = {}
    try:
        for name, prompt, limit in cases:
            ids = tok.encode(prompt, add_special_tokens=False).ids
            record = dict(prompt_ids=ids, prompt=prompt, runs={})
            suite_results[name] = record
            for key, link in (("remote", peer), ("target", None)):
                start = time.monotonic()
                result = generate(
                    dec, pool, disk, m, projection, rank, ids, limit, link
                )
                torch.cuda.synchronize()
                rt.check_health()
                result.update(
                    seconds=time.monotonic() - start, text=tok.decode(result["ids"])
                )
                record["runs"][key] = result
                log(
                    name,
                    key,
                    len(ids),
                    len(result["steps"]),
                    round(result["seconds"], 3),
                    repr(result["text"][:108]),
                )
                Path("suite.json").write_text(json.dumps(suite_results, indent=2))
            a, b = record["runs"].values()
            log("equal", name, a["ids"] == b["ids"])
        log(
            "finished",
            peer.seq,
            torch.cuda.max_memory_allocated(),
            [
                s
                for s in Path("/proc/self/status").read_text().splitlines()
                if s.startswith(("VmRSS:", "VmSwap:"))
            ],
        )
    finally:
        peer.close()
