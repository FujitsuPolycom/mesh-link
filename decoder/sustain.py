"""Measure a single live Mistral stream with exact-length prompts and untrimmed timing windows."""

import argparse
import json
import math
from pathlib import Path
import statistics as st
from generate import generate, tokenize, check, EXE
from mistral_layout import CACHE, ROOT, sha


def prompt_at(n):
    tok, base = tokenize("mistral", "")
    intro = "Use the following expedition notes as background for a novel.\n"
    regions = [
        "glacier",
        "kelp forest",
        "deep trench",
        "coral shelf",
        "undersea cave",
        "seamount",
    ]
    items = [
        "a brass compass",
        "a broken radio",
        "a map written in an unknown language",
        "an empty diving suit",
        "a glowing pearl",
        "a stone tablet",
        "a music box",
    ]
    journal = "".join(
        f"Log {i}: Near the {regions[i % 6]}, the survey robot found {items[i % 7]}. The crew recorded the coordinates before moving on.\n"
        for i in range(1, 170)
    )
    end = "\nBegin a detailed 2000-word adventure story based on these notes. Start with a dramatic discovery and write continuous prose, with dialogue and vivid descriptions. Do not summarize or outline."

    def tokens(text):
        return tok.encode(text, add_special_tokens=False).ids

    start = tokens(intro + journal)
    take = n - len(base) - len(tokens(end))
    for shift in range(-4, 5):
        if take + shift < 0:
            continue
        p = tok.decode(start[: take + shift]) + end
        if len(tokens(p)) + len(base) == n:
            return p
    raise ValueError("prompt length not reached")


def metrics(result):
    n = len(result["prompt_ids"])
    runs = []
    for i, (first, decode, times) in enumerate(
        zip(
            result["split"]["first_ms"],
            result["split"]["decode_tps"],
            result["split"]["decode_elapsed_ns"],
            strict=True,
        )
    ):
        delta = [b - a for a, b in zip([0] + times, times)]
        check(
            all(t > 0 for t in delta) and len(delta) == len(result["split"]["ids"]) - 1,
            "bad timestamps",
        )
        windows = [
            len(delta[j : j + 64]) * 1e9 / sum(delta[j : j + 64])
            for j in range(0, len(delta), 64)
        ]
        prefix = result["consumer"]["prompt_128_ns"][i]
        check(len(prefix) == (n - 1) // 128, "prompt sample count")
        runs.append(
            dict(
                prompt=n,
                output=len(delta) + 1,
                first_ms=first,
                prompt_tps=n * 1000 / first,
                decode_tps=decode,
                p50_ms=st.median(delta) / 1e6,
                p99_ms=sorted(delta)[math.ceil(0.99 * len(delta)) - 1] / 1e6,
                worst_ms=max(delta) / 1e6,
                window64_tps=windows,
                prompt128_tps=[128e9 / (b - a) for a, b in zip([0] + prefix, prefix)],
            )
        )
    return runs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("length", type=int)
    p.add_argument("--output", type=int, default=512)
    p.add_argument("--reps", type=int, default=1)
    args = p.parse_args()
    if args.out.exists():
        p.error("choose a new output path")
    prompt = prompt_at(args.length)
    check(
        len(tokenize("mistral", prompt)[1]) == args.length, "unexpected template length"
    )
    print("Starting", args.length, args.output, flush=True)
    r = generate("mistral", prompt, args.output, args.reps, False)
    r["measurements"] = metrics(r)
    paths = [
        ROOT / "src/main.rs",
        ROOT / "src/weights.rs",
        ROOT / "generate.py",
        ROOT / "sustain.py",
        ROOT / "decoder.cu",
        EXE,
        ROOT / "target-linux/release/mesh-decoder",
        CACHE / "mistral.cubin",
    ]
    r["sha256"] = {x.relative_to(ROOT).as_posix(): sha(x) for x in paths}
    with args.out.open("x", encoding="utf8") as f:
        json.dump(r, f, indent=2)
    print(json.dumps(r["measurements"]), flush=True)
