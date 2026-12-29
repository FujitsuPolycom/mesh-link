"""Bounded TP3 soak with isolated draft replay and periodic target controls."""

from pathlib import Path
from collections import Counter
import datetime as dt
import hashlib
import json
import os
import subprocess
import time
import torch
import torch.distributed as dist
from tokenizers import Tokenizer
from target import ROOT, log
from paired import Recorder
from generate import stream, generate


def write(path, obj):
    p = Path(path)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(p)


def prompts(cycle):
    length = [16, 24, 31, 11, 19][cycle % 5]
    station = ["Magnolia", "Orchid", "Cedar", "Maple", "Jasmine"][cycle % 5]
    return [
        (
            "numbers",
            "Continue the sequence by spelling out the integers in English, with one number per line.\n1. one\n2. two\n3. three\n4. four\n",
            [144, 160, 128, 144][cycle % 4],
        ),
        (
            "lookup",
            f"Read the observations below and complete the last sentence.\nThe observation station is named {station}.\n"
            + "".join(
                f"Entry {i} reports clear skies above the valley.\n"
                for i in range(length)
            )
            + "The name of the observation station is",
            16,
        ),
        ("powers", "The first ten powers of two, beginning with 1, are 1, 2, 4,", 32),
        (
            "code",
            "Implement an LRU cache in Python.\n\n```python\nfrom collections import OrderedDict\n\nclass LRUCache:\n",
            [48, 64, 80][cycle % 3],
        ),
    ]


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def resource():
    status = Path("/proc/self/status").read_text().splitlines()
    result = {
        s.split(":")[0]: int(s.split()[1])
        for s in status
        if s.startswith(("VmRSS:", "VmSwap:"))
    }
    result["allocated"] = torch.cuda.memory_allocated()
    result["free"] = torch.cuda.mem_get_info()[0]
    try:
        result["temperature"] = int(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                timeout=6,
                text=True,
            ).strip()
        )
    except (ValueError, subprocess.SubprocessError, OSError):
        result["temperature"] = None
    return result


def soak(dec, pool, disk, m, projection, rank, rt):
    end = int(os.environ["END_AT"])
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    peers = [Recorder(rank) for _ in range(4)]
    totals = Counter()
    stats = {
        "started": utc(),
        "rank": rank,
        "phase": "running",
        "cycles": 0,
        "stop_epoch": end,
        "totals": {},
    }
    write("summary.json", stats)
    journal = Path("cycles.jsonl").open("x")
    try:
        for cycle in range(1, 5001):
            # All ranks take exactly the same branch at every boundary.
            stop = torch.tensor(
                [int(rank == 0 and time.time() >= end)], dtype=torch.int32
            )
            dist.broadcast(stop, 0)
            if stop.item():
                break
            start = time.monotonic()
            n = 4 if cycle % 2 else 2
            order = [0, 1, 2, 3] if n == 4 else ([0, 1] if cycle % 4 == 2 else [2, 3])
            cases = prompts(cycle - 1)
            # Rotate the workload assigned to the cache slots.
            if cycle > 1:
                shift = ((cycle - 1) // 2) % 4
                cases = cases[shift:] + cases[:shift]
            active = {}
            results = {}
            pool.clear_for_preparation()
            for i in order:
                peer = peers[i]
                peer.history.clear()
                name, text, limit = cases[i]
                ids = tok.encode(text, add_special_tokens=False).ids
                assert len(ids) + limit + 8 < 512
                results[i] = dict(name=name, prompt_ids=ids, limit=limit)
                active[i] = stream(
                    dec,
                    pool,
                    disk,
                    m,
                    projection,
                    rank,
                    ids,
                    limit,
                    peer,
                    slot=i + 1,
                    reset=False,
                )
            while active:
                for i in list(active):
                    try:
                        next(active[i])
                    except StopIteration as done:
                        result = done.value
                        rec = results[i]
                        assert len(result["ids"]) == rec["limit"]
                        rec["ids"] = result["ids"]
                        rec["rounds"] = len(result["steps"])
                        rec["accepted"] = sum(s["accepted"] for s in result["steps"])
                        rec["frames"] = len(peers[i].history)
                        rec["first"] = tok.decode(result["ids"])[:90]
                        del active[i]
            live = time.monotonic() - start
            torch.cuda.synchronize()
            rt.check_health()
            for i in reversed(order):
                peers[i].check()
            # Rotate a full single-stream target-only comparison on every fourth
            # cycle, plus all four requests at startup. Preserve any divergence.
            controls = (
                order
                if cycle == 1
                else ([order[(cycle // 4) % n]] if cycle % 4 == 0 else [])
            )
            for i in controls:
                rec = results[i]
                ref = generate(
                    dec,
                    pool,
                    disk,
                    m,
                    projection,
                    rank,
                    rec["prompt_ids"],
                    rec["limit"],
                )
                first = next(
                    (
                        j
                        for j, (a, b) in enumerate(
                            zip(rec["ids"], ref["ids"], strict=True)
                        )
                        if a != b
                    ),
                    None,
                )
                rec["first_difference"] = first
                if first is not None:
                    rec["target_ids"] = ref["ids"]
            digest = hashlib.sha256(
                json.dumps(results, sort_keys=True).encode()
            ).hexdigest()
            hashes = [None] * 3
            dist.all_gather_object(hashes, digest)
            if len(set(hashes)) != 1:
                raise RuntimeError("ranks disagree on verification history")
            mem = resource()
            if mem["temperature"] is not None and mem["temperature"] >= 90:
                raise RuntimeError("temperature guard")
            if mem["VmSwap"] > 262144:
                raise RuntimeError("process swap guard")
            rt.check_health()
            record = dict(
                cycle=cycle,
                time=utc(),
                streams=n,
                live_seconds=live,
                seconds=time.monotonic() - start,
                requests=results,
                hash=digest,
                resources=mem,
            )
            journal.write(json.dumps(record) + "\n")
            journal.flush()
            os.fsync(journal.fileno())
            totals.update(
                cycles=1,
                requests=n,
                controls=len(controls),
                differences=sum(
                    results[i]["first_difference"] is not None for i in controls
                ),
                tokens=sum(r["limit"] for r in results.values()),
                frames=sum(r["frames"] for r in results.values()),
                matched_draft_ids=7 * sum(r["frames"] for r in results.values()),
                rounds=sum(r["rounds"] for r in results.values()),
                accepted=sum(r["accepted"] for r in results.values()),
            )
            totals[f"cycles_{n}"] += 1
            stats.update(
                cycles=cycle,
                updated=utc(),
                totals=dict(totals),
                last_resources=mem,
                last_digest=digest,
            )
            write("summary.json", stats)
            log(
                "soak",
                cycle,
                n,
                totals["matched_draft_ids"],
                "matched draft IDs",
                totals["differences"],
                "target differences",
            )
        stats.update(phase="finished", updated=utc())
        write("summary.json", stats)
    except BaseException as exc:
        stats.update(
            phase="failed", updated=utc(), error=f"{type(exc).__name__}: {exc}"[:600]
        )
        write("summary.json", stats)
        raise
    finally:
        journal.close()
        for peer in peers:
            peer.close()
