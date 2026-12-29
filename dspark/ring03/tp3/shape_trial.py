"""Replay fixed prefixes and independent one-token controls at each target width."""

from pathlib import Path
import json
import torch

from branch_lab import trial, copy_state, set_pair
from forward import setmeta
from hf_history import validate_selection
from long_lab import memory
from long_policy import RollingNoise
from proposal import Remote, consensus
from target import D, log


def graph(graphs, rows, pair=False):
    key = "pair" if pair else False
    return graphs[key if rows == 8 else (rows, key)]


def fixed(graphs, pool, rank, channel, control, sample):
    """Vary the physical graph at the same committed prefix and absolute draw."""
    assert control["ids"][:5] == [223, 1069, 14, 4588, 1999]
    assert sample["ids"][:5] == [223, 1069, 14, 4588, 29]
    prompt = control["prompt"]
    pos = len(prompt) + 3
    assert pos == 20 and control["seed"] == sample["seed"]
    bank = RollingNoise(control["seed"], D, rank, width=16)
    try:
        noise = bank[pos : pos + 1].clone()
    finally:
        bank.close()
    results = []
    state = [pool.backing, *pool.pages.values()]
    for initial in (8, 12, 16):
        pool.clear_for_preparation()
        graphs[128].run(prompt, draft=False)
        graphs[128].replay.finish(len(prompt))
        m, disk, dec, _ = graph(graphs, initial)
        setmeta(m, len(prompt), control["ids"][:3])
        history = dec.table_requests(m)
        disk.stage(prefetch=True)
        _, _, _, records = dec(m, prepublished_raw_history=history)
        dec.commit(m.lengths, records, m)
        assert pool.region("engram_history")[1].tolist() == control["ids"][:3]
        snapshot = [t.clone() for t in state]
        base = {}
        for rows in (8, 12, 16):
            for kind in ("one", "line", "fork", "repeat"):
                for dst, src in zip(state, snapshot, strict=True):
                    dst.copy_(src)
                m, disk, dec, _ = graph(graphs, rows, kind == "fork")
                main, alt = sample["steps"][1]["paths"]
                if kind == "fork":
                    copy_state(pool, 1, 2, 16)
                    set_pair(m, pos, [main[: rows - 3], alt])
                else:
                    setmeta(m, pos, main[:rows] if kind == "line" else main[:1])
                raw = dec.table_requests(m)
                assert raw[0].tolist() == control["ids"][:3]
                disk.stage(prefetch=True)
                _, logits, _, _ = dec(m, prepublished_raw_history=raw)
                assert torch.isfinite(logits[0]).all()
                selection = torch.cat(dec.selection_checks)
                assert (selection[:, 1:3] == 1).all()
                vote = consensus(logits[:1], rank, channel, noise)[0]
                row = logits[0].float()
                if kind == "one":
                    base[rows] = row.clone()
                result = dict(
                    initial=initial,
                    rows=rows,
                    kind=kind,
                    vote=vote,
                    changed_from_one=int((row != base[rows]).sum()),
                    changed_from_eight=int((row != base[8]).sum()),
                    max_delta_from_eight=float((row - base[8]).abs().max()),
                )
                if rank == 0:
                    result.update(
                        scores={
                            str(t): [
                                float(row[t]),
                                float(noise[0, t]),
                                float(row[t] + noise[0, t]),
                            ]
                            for t in (1999, 29)
                        }
                    )
                results.append(result)
        del snapshot
    return results


def run(graphs, pool, rank, channel, rt):
    source = json.loads(Path("fixed-horizon.json").read_text())
    peer = Remote(rank)
    peer.channel = channel
    graphs["prefill"] = graphs[128]

    def get(topic, variant):
        return next(
            r for r in source if r["topic"] == topic and r["variant"] == variant
        )

    checks = fixed(
        graphs, pool, rank, channel, get("warm", "target"), get("warm", "wide16")
    )
    log("fixed prefix", [x["vote"] for x in checks])
    result = dict(fixed=checks, controls=[])
    for topic in ("warm", "prose", "code", "report"):
        target = get(topic, "target")
        schedule = [
            s["rows"]
            for s in get(topic, "adaptive")["steps"]
            for _ in range(s["committed"])
        ]
        assert len(schedule) == len(target["ids"]) - 1
        for rows in (8, 12, 16, "adaptive") if len(set(schedule)) > 1 else (8, 12, 16):
            views = dict(graphs)
            if rows == "adaptive":
                views["target_schedule"] = schedule
            else:
                views[False] = graph(graphs, rows)
            stream = RollingNoise(target["seed"], D, rank, width=16)
            try:
                rec = trial(
                    views,
                    pool,
                    rank,
                    peer,
                    target["prompt"],
                    len(target["ids"]),
                    "target",
                    rt,
                    noise=stream,
                )
            finally:
                stream.close()
            rec["prompt_checks"] = graphs[128].replay.finish(len(target["prompt"]))
            validate_selection(rec)
            rec.update(
                rows=rows,
                topic=topic,
                seed=target["seed"],
                rss=memory(),
                free=torch.cuda.mem_get_info()[0],
            )
            result["controls"].append(rec)
            Path("branch.tmp").write_text(json.dumps(result))
            Path("branch.tmp").replace("branch.json")
            log(
                topic,
                rows,
                "single live token",
                "matches wide",
                rec["ids"]
                == get(topic, "adaptive" if rows == "adaptive" else f"wide{rows}")[
                    "ids"
                ],
                "matches eight",
                rec["ids"] == target["ids"],
                memory(),
            )
    log("finished", memory())
