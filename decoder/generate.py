"""Single-request, greedy two-host inference. Run from workstation."""

import argparse
import json
import re
import statistics
import subprocess as sp
import threading
import time
from pathlib import Path
from tokenizers import Tokenizer
from prepare import CACHE, MODELS, ROOT, folder

PEER = "192.0.2.10"
LOCAL = "192.0.2.11"
EXE = ROOT / "target/release/mesh-decoder.exe"
SSH = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=6", "rtx5090-host"]


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def tokenize(m, prompt):
    # These are the pinned template expansions for a single user turn with thinking off.
    if m in ("mistral", "mistral21"):
        from mistral_layout import WEIGHTS

        # The pinned HF tokenizer.json uses an older split rule. Use the
        # checkpoint's Tekken pattern, as in Transformers fix_mistral_regex.
        config = json.loads((WEIGHTS / "tokenizer.json").read_text(encoding="utf8"))
        tekken = json.loads((WEIGHTS / "tekken.json").read_text(encoding="utf8"))
        config["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = tekken[
            "config"
        ]["pattern"]
        tok = Tokenizer.from_str(json.dumps(config, ensure_ascii=False))
        text = (
            "<s>[SYSTEM_PROMPT]You are a helpful assistant.[/SYSTEM_PROMPT][INST]"
            + prompt
            + "[/INST]"
        )
        return tok, tok.encode(text, add_special_tokens=False).ids
    tok = Tokenizer.from_file(str(folder(m) / "tokenizer.json"))
    prefix = (
        "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n"
        if m == "smol"
        else ""
    )
    suffix = "<think>\n\n</think>\n\n" if m == "qwen" else ""
    text = (
        prefix
        + "<|im_start|>user\n"
        + prompt
        + "<|im_end|>\n<|im_start|>assistant\n"
        + suffix
    )
    return tok, tok.encode(text, add_special_tokens=False).ids


def parse(raw, reps):
    rows = []
    digest = None
    memory = None
    prompt_ns = []
    decode_ns = []
    for line in raw.splitlines():
        if line.startswith("PROMPT_NS "):
            prompt_ns.append(json.loads(line.split(" ", 1)[1]))
        elif line.startswith("DECODE_NS "):
            decode_ns.append(json.loads(line.split(" ", 1)[1]))
        elif line.startswith("VRAM "):
            fields = ("weights", "free_before", "free_after", "total")
            memory = dict(zip(fields, map(int, line.split()[1:]), strict=True))
        elif line.startswith("LOGITS "):
            digest = line.split()[1]
        elif line.startswith("RESULT "):
            _, rep, prefill, decode, ids = line.split(" ", 4)
            check(int(rep) == len(rows), "out-of-order results")
            ids = json.loads(ids)
            check(
                ids and (not rows or rows[0]["ids"] == ids), "nondeterministic tokens"
            )
            rows.append(
                dict(ids=ids, first_ms=int(prefill) / 1e6, decode_ms=int(decode) / 1e6)
            )
    check(len(rows) == reps + 1, "incomplete inference")
    steps = len(rows[0]["ids"]) - 1
    check(
        len(prompt_ns) == len(decode_ns) == reps
        and all(len(run) == steps for run in decode_ns),
        "missing timing data",
    )
    speed = [1e3 * steps / r["decode_ms"] for r in rows[1:]] if steps else []
    return dict(
        ids=rows[0]["ids"],
        logits_fnv64=digest,
        first_ms=[r["first_ms"] for r in rows[1:]],
        decode_tps=speed,
        cuda_bytes=memory,
        prompt_128_ns=prompt_ns,
        decode_elapsed_ns=decode_ns,
    )


def local(role, m, addr, params, reps):
    result = sp.run(
        [EXE, role, m, addr, LOCAL, *params],
        cwd=CACHE,
        text=True,
        capture_output=True,
        timeout=120 + (reps + 1) * 600,
    )
    check(result.returncode == 0, result.stderr)
    return parse(result.stdout, reps)


def generate(m, prompt, count, reps, verify):
    start = time.perf_counter()
    check(m in (*MODELS, "mistral", "mistral21"), "unknown model")
    tok, ids = tokenize(m, prompt)
    capacity = 4096 if m in ("mistral", "mistral21") else 512
    check(
        1 <= count <= capacity and len(ids) + count <= capacity,
        f"{capacity} token budget exceeded ({len(ids)} prompt + {count} output)",
    )
    check(1 <= reps <= 20, "repetitions must be 1..20")
    if m in ("mistral", "mistral21"):
        from mistral_layout import remote_path

        directory = remote_path()
    else:
        directory = (CACHE / "peer.txt").read_text().strip()
        check(
            re.fullmatch(r"/var/tmp/mesh-decode\.[a-zA-Z0-9]{10}", directory),
            "unexpected remote directory",
        )
    params = [",".join(map(str, ids)), str(count), str(reps)]
    with sp.Popen(
        SSH
        + ["cd", directory, "&&", "./mesh-decoder", "first", m, PEER, LOCAL, *params],
        stdout=sp.PIPE,
        stderr=sp.PIPE,
        text=True,
    ) as peer:
        reader = None
        try:
            line = peer.stdout.readline().strip()
            check(
                re.fullmatch(r"PORT [0-9]+", line),
                "Worker failed to start. Check local and remote files, or run setup.py again.",
            )
            # Drain per-token timings while the client runs, even on small Windows pipes.
            reports = []
            reader = threading.Thread(target=lambda: reports.append(peer.stdout.read()))
            reader.start()
            try:
                last = local("last", m, PEER + ":" + line.split()[1], params, reps)
            except RuntimeError as error:
                if peer.poll() is not None:
                    raise RuntimeError(f"{error}\n{peer.stderr.read()}") from error
                raise
            peer.wait(timeout=30)
            reader.join()
            check(peer.returncode == 0, peer.stderr.read())
            first = parse(reports[0], reps)
        finally:
            if peer.poll() is None:
                peer.kill()
            if reader is not None:
                reader.join()
    check(first["ids"] == last["ids"] and last["logits_fnv64"], "peer mismatch")
    seconds = time.perf_counter() - start
    full = None
    alternate = None
    if verify and m in ("mistral", "mistral21"):
        alternate = generate(
            "mistral21" if m == "mistral" else "mistral", prompt, count, 1, False
        )
        check(
            last["ids"] == alternate["consumer"]["ids"], "changed cut altered token IDs"
        )
        check(
            last["logits_fnv64"] == alternate["consumer"]["logits_fnv64"],
            "changed cut altered logits",
        )
    elif verify:
        full = local("full", m, "unused", params, reps)
        check(last["ids"] == full["ids"], "split and single GPU tokens differ")
        check(
            last["logits_fnv64"] == full["logits_fnv64"],
            "split and single GPU logits differ",
        )
    text = tok.decode(last["ids"], skip_special_tokens=True)
    return dict(
        model=m,
        prompt=prompt,
        prompt_ids=ids,
        text=text,
        requested_tokens=count,
        split=first,
        consumer=last,
        single=full,
        split_wall_seconds=seconds,
        alternate=alternate,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument("--model", choices=[*MODELS, "mistral", "mistral21"], default="qwen")
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.out and a.out.exists():
        p.error("choose a fresh results path")
    result = generate(a.model, a.prompt, a.tokens, a.reps, a.verify)
    print(result["text"])
    print(f"{len(result['split']['ids'])} output tokens including any stop token")
    for key in ["split", "single"]:
        row = result[key]
        if row and row["decode_tps"]:
            print(f"{key} median {statistics.median(row['decode_tps']):.1f} tok/s")
    if a.verify:
        placements = "20/20 and 21/19" if result["alternate"] else "split and single"
        print(f"PASS: identical token IDs and full-logit digest ({placements})")
    if a.out:
        with a.out.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
