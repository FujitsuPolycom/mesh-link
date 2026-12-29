"""Stream independent Qwen4 requests from the resident rtx5090-host / workstation pair."""

import argparse
import contextlib
import json
from pathlib import Path
import subprocess as sp
import sys
import time
from tokenizers.decoders import DecodeStream

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate import CACHE, REMOTE, ROOT, WSL, check, make_tasks, single


def get(worker, tag):
    line = worker.stdout.readline()
    if not line.startswith(tag + " "):
        raise RuntimeError(f"expected {tag}, got {line[:100]!r}")
    return line.split(" ", 1)[1].strip()


@contextlib.contextmanager
def session():
    command = [*REMOTE[:-1], "full/speed/session.py", "first", "0"]
    with sp.Popen(command, stdin=sp.PIPE, stdout=sp.PIPE, text=True) as first:
        try:
            port = str(int(get(first, "PORT")))
            cmd = [*WSL[:-2], "speed/session.py", "last", port]
            with (
                (CACHE / "stage-two.bin").open("rb") as f,
                sp.Popen(cmd, cwd=ROOT, stdin=f, stdout=sp.PIPE, text=True) as last,
            ):
                try:
                    wait = max(float(get(first, "READY")), float(get(last, "READY")))
                    print(
                        f"Both stages ready in {wait:.1f} s. Each prompt starts a new sequence.",
                        file=sys.stderr,
                        flush=True,
                    )
                    yield first, last
                    first.stdin.close()
                    check(
                        first.wait(timeout=30) == 0 and last.wait(timeout=30) == 0,
                        "worker exit failed",
                    )
                finally:
                    if last.poll() is None:
                        last.kill()
        finally:
            if first.poll() is None:
                first.kill()


def request(first, last, tok, ids, limit):
    stream = DecodeStream(skip_special_tokens=True)
    start = time.monotonic()
    first.stdin.write(json.dumps([ids, limit]) + "\n")
    first.stdin.flush()
    seen = []
    line = last.stdout.readline()
    while line.startswith("TOKEN "):
        token = int(line.split()[1])
        seen.append(token)
        part = stream.step(tok, token)
        if part:
            print(part, end="", flush=True)
        line = last.stdout.readline()
    print(flush=True)
    check(line.startswith("REPORT "), "missing receiver result")
    tail = json.loads(line.split(" ", 1)[1])
    head = json.loads(get(first, "REPORT"))
    check(seen == head["ids"] == tail["ids"] and seen, "output mismatch")
    check(head["boundary_sha256"] == tail["boundary_sha256"], "residual mismatch")
    rate = head["tps"]
    elapsed = time.monotonic() - start
    print(
        f"{len(seen)} tokens · first {head['first_ms']:.1f} ms · {rate or 0:.2f} tok/s · {elapsed:.2f} s",
        file=sys.stderr,
        flush=True,
    )
    return dict(
        input_ids=ids,
        limit=limit,
        first=head,
        last=tail,
        text=tok.decode(seen, skip_special_tokens=True),
        elapsed=elapsed,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompts", nargs="*")
    p.add_argument("--tokens", type=int, default=96)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--verify",
        action="store_true",
        help="compare supplied prompts with the original single-GPU implementation",
    )
    a = p.parse_args()
    if not 1 <= a.tokens < 512:
        p.error("invalid output limit")
    if a.out and a.out.exists():
        p.error("use a fresh output path")
    if a.verify and not a.prompts:
        p.error("supply prompts to verify")
    tok, tasks = make_tasks(a.prompts, a.tokens)
    reference = single(tasks) if a.verify else None
    results = []
    with session() as pair:
        if tasks:
            for ids, n in tasks:
                results.append(request(*pair, tok, ids, n))
        else:
            while True:
                try:
                    prompt = input("Qwen4 > ")
                except (EOFError, KeyboardInterrupt):
                    break
                if prompt.strip() in ("/quit", "/exit"):
                    break
                if not prompt.strip():
                    continue
                try:
                    _, [(ids, n)] = make_tasks([prompt], a.tokens)
                except RuntimeError as e:
                    print(str(e), file=sys.stderr)
                    continue
                results.append(request(*pair, tok, ids, n))
    if a.out:
        with a.out.open("x", encoding="utf8") as f:
            json.dump(dict(requests=results, reference=reference), f, indent=2)
    if reference:
        for control, r in zip(reference["results"], results, strict=True):
            check(r["last"]["ids"] == control["ids"], "token mismatch")
            check(
                r["last"]["logits_sha256"] == control["logits_sha256"], "logit mismatch"
            )
        print(
            "All token IDs and logit hashes match the eager control.", file=sys.stderr
        )


if __name__ == "__main__":
    main()
