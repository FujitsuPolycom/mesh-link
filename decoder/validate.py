"""Compare complete greedy generations on one and two GPUs."""

import hashlib
import json
import statistics
import sys
from pathlib import Path
from generate import EXE, generate
from prepare import ROOT, CACHE, MODELS

PROMPTS = [
    ("fact", "What is the capital of France? Answer in one sentence.", 24),
    ("explain", "Explain why the sky looks blue in simple terms.", 96),
    (
        "story",
        "Write a short story about a small robot that discovers a library under the sea.",
        128,
    ),
    (
        "long",
        "Repeat exactly the last word of this list, with no other text.\n"
        + "red green blue " * 104
        + "orange",
        24,
    ),
]


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    out = Path(sys.argv[1])
    if out.exists():
        raise FileExistsError(out)
    sources = [
        EXE,
        ROOT / "target-linux/release/mesh-decoder",
        ROOT / "decoder.cu",
        ROOT / "src/main.rs",
        ROOT / "generate.py",
        ROOT / "prepare.py",
        ROOT / "validate.py",
        ROOT.parent / "native/src/cuda.rs",
    ]
    for m in MODELS:
        sources.extend(CACHE / f"{m}.{e}" for e in ["first", "last", "cubin"])
    results = []
    for m in MODELS:
        for kind, prompt, count in PROMPTS:
            r = generate(m, prompt, count, 5, True)
            if kind == "fact":
                ref = json.loads((CACHE / f"{m}-ref.json").read_text())
                if (
                    ref["ids"] != r["prompt_ids"]
                    or ref["generated"] != r["split"]["ids"]
                ):
                    raise ValueError("independent Transformers reference mismatch")
                r["transformers"] = ref
            r["case"] = kind
            results.append(r)
            print(
                m,
                kind,
                len(r["prompt_ids"]),
                len(r["split"]["ids"]),
                *(
                    round(statistics.median(r[key]["decode_tps"]), 1)
                    if r[key]["decode_tps"]
                    else None
                    for key in ["split", "single"]
                ),
                flush=True,
            )
    out.write_text(
        json.dumps(
            dict(
                sha256={str(p.relative_to(ROOT.parent)): digest(p) for p in sources},
                runs=results,
            ),
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
