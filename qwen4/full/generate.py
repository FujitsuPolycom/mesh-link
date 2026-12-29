"""Run the full Qwen4 checkpoint split across the two 5090s, with an optional single-GPU control."""

import argparse
import json
import subprocess as sp
import hashlib
import time
from pathlib import Path
from tokenizers import Tokenizer
from stage_files import ROOT, CACHE, PEER, SSH, PY

WSL = [
    "wsl.exe",
    "-d",
    "Ubuntu",
    "-e",
    "/opt/venvs/hf-main/bin/python",
    "-Bu",
    "worker.py",
    "last",
]
REMOTE = SSH + [
    "cd",
    PEER,
    "&&",
    "export",
    f"PYTHONPATH={PEER}/deps:{PEER}/recipes:{PEER}/core:{PEER}/fi/flashinfer/experimental/b12x/_compat:{PEER}/fi",
    f"XDG_CACHE_HOME={PEER}/artifacts",
    f"CUDA_CACHE_PATH={PEER}/artifacts/cuda",
    f"TRITON_CACHE_DIR={PEER}/artifacts/triton",
    "&&",
    PY,
    "-Bu",
    "full/worker.py",
]


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def parse(stdout):
    lines = [line for line in stdout.splitlines() if line.startswith("REPORT ")]
    check(len(lines) == 1, "worker did not return exactly one report")
    return json.loads(lines[0][7:])


def make_tasks(prompts, tokens):
    tok = Tokenizer.from_file(str(CACHE / "tokenizer.json"))

    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids

    tasks = []
    for prompt in prompts:
        content = ids(prompt)
        check(len(content) > 0 and max(content) < 248044, "ordinary text prompts only")
        tokens_in = (
            ids(
                "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
            )
            + content
            + ids("<|im_end|>\n<|im_start|>assistant\n<think></think>")
        )
        check(
            1 <= tokens and len(tokens_in) + tokens <= 512, "512 total tokens supported"
        )
        tasks.append((tokens_in, tokens))
    return tok, tasks


def single(tasks):
    r = sp.run(
        REMOTE + ["single", "0"],
        input=json.dumps(tasks) + "\n",
        text=True,
        stdout=sp.PIPE,
        check=True,
        timeout=1200,
    )
    return parse(r.stdout)


def split(tasks):
    with sp.Popen(
        REMOTE + ["first", "0"], stdin=sp.PIPE, stdout=sp.PIPE, text=True
    ) as p:
        try:
            line = p.stdout.readline().split()
            check(
                len(line) == 2 and line[0] == "PORT" and line[1].isdigit(),
                "no active peer",
            )
            p.stdin.write(
                json.dumps([(t[0], t[1], t[2] if len(t) > 2 else False) for t in tasks])
                + "\n"
            )
            p.stdin.close()
            with (CACHE / "stage-two.bin").open("rb") as f:
                child = sp.run(
                    WSL + [line[1]], cwd=ROOT, stdin=f, stdout=sp.PIPE, timeout=1200
                )
            check(child.returncode == 0, "second stage failed")
            data = p.stdout.read()
            check(p.wait(timeout=25) == 0, "first stage failed")
            return parse(data), parse(child.stdout.decode())
        finally:
            if p.poll() is None:
                p.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", nargs="+")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--single-only", action="store_true")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("output file exists")
    tok, tasks = make_tasks(args.prompts, args.tokens)
    begin = time.monotonic()
    data = {
        "prompts": args.prompts,
        "inputs": tasks,
        "checkpoint": "local-inference-lab/Qwen4-35B-A3B-NVFP4@79ff2f57e1debb9133b79db88fccacb63019268c",
    }
    if args.single_only or args.verify:
        data["reference"] = single(tasks)
        for r in data["reference"]["results"]:
            print("single:", tok.decode(r["ids"], skip_special_tokens=True), flush=True)
    if not args.single_only:
        first, last = split(tasks)
        data.update(first=first, last=last)
        for a, b in zip(first["results"], last["results"], strict=True):
            check(
                a["ids"] == b["ids"] and a["boundary_sha256"] == b["boundary_sha256"],
                "wire mismatch",
            )
            print("split:", tok.decode(b["ids"], skip_special_tokens=True), flush=True)
            print(
                "prompt + first token ms",
                round(a["first_ms"], 1),
                "decode tok/s",
                round(a["tps"] or 0, 2),
                "BF16 bytes",
                a["activation_bytes"],
            )
        if args.verify:
            data["same_tokens"] = [
                a["ids"] == b["ids"]
                for a, b in zip(
                    data["reference"]["results"], last["results"], strict=True
                )
            ]
            data["same_logits"] = [
                a["logits_sha256"] == b["logits_sha256"]
                for a, b in zip(
                    data["reference"]["results"], last["results"], strict=True
                )
            ]
            print(
                "token parity", data["same_tokens"], "logit parity", data["same_logits"]
            )
    data["seconds"] = time.monotonic() - begin
    data["source"] = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in [
            *ROOT.glob("*.py"),
            ROOT / "expert.cu",
            CACHE / "expert.cubin",
            CACHE / "config.json",
            CACHE / "tokenizer.json",
        ]
    }
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(data, f, indent=2)
    if args.verify and not args.single_only:
        check(all(data["same_tokens"]), "token mismatch, see saved report")
        check(all(data["same_logits"]), "logit mismatch, see saved report")


if __name__ == "__main__":
    main()
