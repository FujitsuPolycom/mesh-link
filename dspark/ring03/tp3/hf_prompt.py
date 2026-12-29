"""Run raw completions sequentially with a single TP3 and RTX 5090 load."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess as sp
import sys
import time

from checkout_lab import HOSTS, remote, setup
from hf_lab import SNAPSHOT, rank, worker
from hf_report import check, identity, selection_checks
from hf_requests import needs_history, PROMPT_ROWS, DRAFT_POLICIES


def send(i, filename, data):
    assert filename in ("raw.txt", "prompt.json")
    sp.run(
        ["ssh", "-T", HOSTS[i], f"set -eu; {setup(i)}\numask 077; cat > {filename}"],
        input=data,
        check=True,
        timeout=30,
    )


def verify(results, peer, request):
    return verify_all(results, peer, [request])[0]


def verify_all(results, peer, requests):
    wide = needs_history(requests)
    assert len(results) == 3 and all(
        len(rank_rows) == 2 * len(requests) for rank_rows in results
    )
    for rank_rows in results:
        assert list(map(identity, rank_rows)) == list(map(identity, results[0]))
        for r in rank_rows:
            if wide:
                selection_checks(r)
    events = []
    drafts = []
    for i, request in enumerate(requests):
        control, draft = results[0][2 * i : 2 * i + 2]
        assert control["arm"] == "target" and draft["arm"] == "trim"
        if "draft_policy" in request:
            mode = request["draft_policy"]
            use_encoder = bool(
                request.get("encoder_prefill")
                and len(request["ids"]) > request.get("prefill_rows", 128) + 256
            )
            assert all(
                row[2 * i + 1]["variant"] == mode
                and row[2 * i + 1]["encoder_enabled"] == use_encoder
                for row in results
            )
            portion = peer[len(events) : len(events) + 1 + len(draft["steps"])]
            assert all(frame[6] == int(mode != "standard") for frame in portion)
        for rank_rows in results:
            assert all(
                r["prompt"] == request["ids"]
                and r.get("capacity", 128) == request.get("prefill_rows", 128)
                and r["seed"] == request["seed"]
                and r["temperature"] == 1
                and len(r["ids"]) == request["tokens"]
                for r in rank_rows[2 * i : 2 * i + 2]
            )
        assert control["ids"] == draft["ids"] and not check(control)
        events.extend(check(draft))
        drafts.append(draft)
    assert [(i, *e) for i, e in enumerate(events, 1)] == [
        (r[0], r[1], r[2], r[4]) for r in peer
    ]
    return drafts


def run(
    text,
    tokens,
    seed,
    *,
    prefill_rows=128,
    draft_policy="ahead",
    encoder_prefill=False,
    tune_worker=False,
):
    return run_all(
        [text],
        tokens,
        seed,
        prefill_rows=prefill_rows,
        draft_policy=draft_policy,
        encoder_prefill=encoder_prefill,
        tune_worker=tune_worker,
    )[0]


def run_all(
    texts,
    tokens,
    seed,
    *,
    prefill_rows=128,
    draft_policy="ahead",
    encoder_prefill=False,
    tune_worker=False,
):
    if not __debug__:
        raise RuntimeError("qualification requires Python assertions")
    if remote(3, setup(3) + "ss -ltnH 'sport = :29858'"):
        raise RuntimeError("the dedicated draft port is busy")
    for i in range(3):
        remote(
            i,
            setup(i)
            + """test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test ! -f native.pid || test "$(readlink /proc/$(cat native.pid)/cwd || true)" != "$PWD" """,
        )
    send(0, "raw.txt", json.dumps(texts).encode())
    ids = json.loads(
        remote(
            0,
            setup(0)
            + f"""
test "$(findmnt -no SOURCE,FSTYPE -T "$(realpath -e {SNAPSHOT})")" = "/dev/nvme0n1p2 ext4"
/opt/venvs/gb10/bin/python -B -c 'import json;from tokenizers import Tokenizer;tok=Tokenizer.from_file("{SNAPSHOT}/tokenizer.json");print(json.dumps([tok.encode(x,add_special_tokens=False).ids for x in json.load(open("raw.txt"))]))'
""",
        )
    )
    requests = [
        dict(
            ids=x,
            tokens=tokens,
            seed=seed,
            prefill_rows=prefill_rows,
            draft_policy=draft_policy,
            encoder_prefill=encoder_prefill,
        )
        for x in ids
    ]
    needs_history(requests)
    if prefill_rows > 128:
        print(
            "Experimental bounded decoder replay can change the completion at the same seed.",
            file=sys.stderr,
        )
    for i in range(3):
        send(i, "prompt.json", json.dumps(requests).encode())
    print(
        f"Preparing 5090 and checking checkpoint shards for {len(ids)} prompt(s), {sum(map(len, ids))} input tokens.",
        file=sys.stderr,
        flush=True,
    )
    deadline = (
        time.monotonic()
        + (1800 if tune_worker else 600)
        + sum(len(x) + 2 * tokens for x in ids) / 10
    )
    with ThreadPoolExecutor(4) as pool:
        peer = pool.submit(worker, tune=tune_worker, output=sys.stderr)
        try:
            while not remote(3, setup(3) + "ss -ltnH 'sport = :29858'"):
                if peer.done():
                    peer.result()
                    raise RuntimeError("worker exited before readiness")
                if time.monotonic() > deadline:
                    raise TimeoutError("drafter did not start")
                time.sleep(2)
            print("Loading the three target ranks.", file=sys.stderr, flush=True)
            list(pool.map(lambda i: rank(i, "recipeprompt"), range(3)))

            def result(i):
                while time.monotonic() < deadline:
                    status = remote(
                        i, setup(i) + "if test -f native.exit; then cat native.exit; fi"
                    )
                    if status == "0":
                        return json.loads(remote(i, setup(i) + "cat branch.json"))
                    if status:
                        raise RuntimeError(rank(i, "status"))
                    time.sleep(3)
                raise TimeoutError(HOSTS[i])

            results = list(pool.map(result, range(3)))
            peer.result(timeout=30)
            return verify_all(
                results,
                json.loads(remote(3, setup(3) + "cat tree-steps.json")),
                requests,
            )
        finally:
            if not peer.done():
                remote(
                    3,
                    setup(3)
                    + """if test -f draft.pid; then
pid=$(cat draft.pid)
if test "$(readlink /proc/$pid/cwd || true)" = "$PWD" && grep -q server.py /proc/$pid/cmdline; then kill -TERM "$pid"; fi
fi""",
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("prompt", nargs="?")
    inputs.add_argument(
        "--file",
        type=Path,
        action="append",
        help="UTF-8 prompt. Repeat for independent requests in order.",
    )
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=721)
    parser.add_argument(
        "--tune-worker",
        action="store_true",
        help="autotune the 5090's draft kernels during startup (can take several minutes)",
    )
    parser.add_argument(
        "--draft-policy",
        choices=DRAFT_POLICIES,
        default="ahead",
        help="ahead prepares draws on the RTX in parallel, balanced also tries two roots, standard disables GPU read-ahead",
    )
    parser.add_argument(
        "--encoder-prefill",
        action="store_true",
        help="skip decoder work when a later prefill chunk resets its window (512 or 1024 rows)",
    )
    parser.add_argument(
        "--prefill-rows",
        type=int,
        choices=PROMPT_ROWS,
        default=128,
        help="128 preserves the baseline. Larger graphs use bounded suffix replay and can change output.",
    )
    args = parser.parse_args()
    texts = (
        [path.read_text(encoding="utf-8-sig") for path in args.file]
        if args.file
        else [args.prompt]
    )
    try:
        responses = run_all(
            texts,
            args.tokens,
            args.seed,
            prefill_rows=args.prefill_rows,
            draft_policy=args.draft_policy,
            encoder_prefill=args.encoder_prefill,
            tune_worker=args.tune_worker,
        )
    except ValueError as e:
        parser.error(str(e))
    sys.stdout.reconfigure(encoding="utf-8")
    for j, r in enumerate(responses):
        if len(responses) > 1:
            print(f"\n--- {args.file[j].name} ---")
        print(r["text"])
        print(
            f"Validated {len(r['ids'])} IDs, {len(r['steps'])} rounds, {r['prefill'][0]['rows']} feedback rows. "
            f"Draft policy {r['variant']}, encoder-only calls {r.get('prompt_checks', {}).get('encoder_calls', 0)}. "
            f"First token {r['first_ready']:.2f} s, {r['capacity']}-row prefill {len(r['prompt']) / r['prefill_seconds']:.2f} tok/s, fixed-budget decode {r['tps']:.2f} tok/s.",
            file=sys.stderr,
        )
