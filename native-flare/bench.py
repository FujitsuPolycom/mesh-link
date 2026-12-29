"""Measure warm uncached prefill and native speculative decode at concurrency one."""

import argparse
import hashlib
import json
import secrets
import statistics
import time
from pathlib import Path
import requests
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
BASE = "http://127.0.0.1:8079"
MODEL = "qwen4-35b-a3b"
CLIENT = requests.Session()
CLIENT.trust_env = False


def metrics():
    res = CLIENT.get(BASE + "/metrics", timeout=15)
    res.raise_for_status()
    result = {}
    for line in res.text.splitlines():
        if line.startswith("flare_") and "{" not in line:
            key, value, *_ = line.split()
            result[key[6:]] = float(value)
    return result


def issue(route, data):
    start = time.monotonic()
    r = CLIENT.post(BASE + "/v1/" + route, json={"model": MODEL, **data}, timeout=240)
    if not r.ok:
        raise RuntimeError((r.status_code, r.text[:600]))
    reply = r.json()
    return reply, time.monotonic() - start


def evaluate(payload, route):
    before = metrics()
    reply, wall = issue(route, payload)
    after = metrics()

    def delta(k):
        return after[k] - before[k]

    if after["speculative_draft_tokens"] != 5 or delta("requests_completed_total") != 1:
        raise RuntimeError("speculation unavailable or other requests overlapped")
    prefill = delta("request_prefill_seconds_sum")
    decode = delta("request_decode_seconds_sum")
    computed = int(delta("prefill_tokens_total"))
    generated = int(delta("generated_tokens_total"))
    drafts = int(delta("verification_draft_tokens_total"))
    accepted = int(delta("accepted_draft_tokens_total"))
    if not (
        prefill > 0 and decode > 0 and computed > 0 and generated > 1 and drafts > 0
    ):
        raise RuntimeError((prefill, decode, computed, generated, drafts))
    choice = reply["choices"][0]
    output = choice.get("text") or choice.get("message", {}).get("content") or ""
    return dict(
        prompt_tokens=reply["usage"]["prompt_tokens"],
        cached=reply["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0),
        timings=reply.get("timings", {}),
        computed=computed,
        generated=generated,
        prefill_s=prefill,
        decode_s=decode,
        wall_s=wall,
        prefill_tps=computed / prefill,
        decode_tps=(generated - 1) / decode,
        offered=drafts,
        accepted=accepted,
        acceptance=accepted / drafts,
        ttft_ms=delta("time_to_first_token_seconds_sum") * 1000,
        finish=choice.get("finish_reason"),
        first_text=output[:170],
        output_sha256=hashlib.sha256(output.encode()).hexdigest(),
    )


def context_prompt(tok, tag, length):
    def enc(x):
        return tok.encode(x, add_special_tokens=False).ids

    intro = enc(tag + "\nHere are the notes from our field expedition.\n")
    suffix = enc(
        "\nUsing the notes, write a detailed story with dialogue.\nChapter One\n"
    )
    entries = []
    for i in range(length):
        entries += enc(
            f"Day {i}: The research vessel mapped sector {i % 83} and sent its survey robot to inspect the coral reef at a depth of {i % 133 + 11} meters.\n"
        )
        if len(entries) + len(intro) + len(suffix) >= length:
            break
    ids = intro + entries[: length - len(intro) - len(suffix)] + suffix
    if len(ids) != length:
        raise ValueError("prompt length")
    return ids


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--sizes", nargs="+", type=int, default=[512, 2048, 8192, 16384, 32768]
    )
    p.add_argument("--reps", type=int, default=3)
    args = p.parse_args()
    if args.out.exists():
        p.error("choose a fresh path")
    tok = Tokenizer.from_file(str(ROOT.parent / "qwen4/cache/tokenizer.json"))
    issue(
        "chat/completions",
        dict(
            messages=[{"role": "user", "content": "Count out loud to forty."}],
            max_tokens=48,
            reasoning_effort="off",
        ),
    )
    rows = []
    code = "Write a complete Python module implementing an asynchronous least-recently-used cache, followed by thorough unit tests. Include type annotations and docstrings."
    story = "Write a detailed original science fiction story about an ocean explorer and an underwater archive. Include several characters and at least 1,000 words."
    for rep in range(args.reps):
        for name in [*args.sizes, "coding", "story"]:
            tag = secrets.token_hex(9)
            if isinstance(name, int):
                prompt = context_prompt(tok, tag, name)
                record = evaluate(
                    dict(
                        prompt=prompt, max_tokens=128, ignore_eos=True, temperature=0.0
                    ),
                    "completions",
                )
            else:
                prompt = f"{tag} is the document ID. Do not repeat the ID. " + (
                    code if name == "coding" else story
                )
                record = evaluate(
                    dict(
                        messages=[dict(role="user", content=prompt)],
                        max_tokens=512,
                        temperature=0.0,
                        reasoning_effort="off",
                    ),
                    "chat/completions",
                )
            record.update(trial=rep + 1, case=name, tag=tag)
            rows.append(record)
            print(
                rep + 1,
                name,
                record["computed"],
                round(record["prefill_tps"]),
                round(record["decode_tps"], 1),
                record["accepted"],
                record["offered"],
                flush=True,
            )
            args.out.write_text(json.dumps(rows, indent=2))
    for name in [*args.sizes, "coding", "story"]:
        group = [r for r in rows if r["case"] == name]
        print(
            name,
            "medians",
            *(
                round(statistics.median(r[k] for r in group), 2)
                for k in ("prefill_tps", "decode_tps", "ttft_ms")
            ),
        )


if __name__ == "__main__":
    main()
