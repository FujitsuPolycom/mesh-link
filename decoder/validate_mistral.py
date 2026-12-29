"""Run short and sustained greedy workloads. Compare 20/20 with 21/19 on each prompt."""

import argparse
import json
from pathlib import Path
import statistics

from generate import EXE, check, generate
from mistral_layout import CACHE, ROOT, WEIGHTS, command, remote_path, sha
from setup_mistral import verify

CASES = [
    ("math", "What is 1234 + 5678? Give only the number.", 16),
    (
        "story",
        "Write a short story about a small robot that discovers a library under the sea.",
        128,
    ),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--case", choices=[key for key, _, _ in CASES])
    args = p.parse_args()
    if args.out.exists():
        p.error("choose a fresh output file")
    peer = remote_path()
    verify(peer)
    files = [
        EXE,
        ROOT / "target-linux/release/mesh-decoder",
        ROOT / "decoder.cu",
        ROOT / "src/main.rs",
        ROOT / "src/weights.rs",
        ROOT.parent / "native/src/cuda.rs",
        ROOT / "mistral-files.json",
        ROOT / "mistral_layout.py",
        ROOT / "generate.py",
        Path(__file__).resolve(),
        CACHE / "mistral.cubin",
        CACHE / "mistral.last.map",
        CACHE / "mistral21.last.map",
        WEIGHTS / "tokenizer.json",
        WEIGHTS / "tekken.json",
    ]
    hashes = {f.relative_to(ROOT.parent).as_posix(): sha(f) for f in files}
    for m in ("mistral", "mistral21"):
        hashes["peer/" + m + ".first.map"] = command(
            peer, ["sha256sum", m + ".first.map"]
        ).split()[0]
    cases = {}
    for key, prompt, count in CASES:
        if args.case and args.case != key:
            continue
        result = generate("mistral", prompt, count, 3, True)
        for placement in [result, result["alternate"]]:
            source = placement["split"]
            receiver = placement["consumer"]
            check(
                source["cuda_bytes"]["weights"] + receiver["cuda_bytes"]["weights"]
                == 47144806400,
                "wrong weight count",
            )
            check(len(source["ids"]) > 1, "empty or single-token reply")
            check(
                source["ids"] == receiver["ids"]
                and source["ids"] == result["split"]["ids"],
                "token mismatch",
            )
            print(
                placement["model"],
                len(source["ids"]),
                "tokens",
                round(statistics.median(source["decode_tps"]), 2),
                "tok/s",
                flush=True,
            )
        print(result["text"], flush=True)
        cases[key] = result
    with args.out.open("x", encoding="utf8") as f:
        json.dump(dict(sha256=hashes, cases=cases), f, indent=2)


if __name__ == "__main__":
    main()
