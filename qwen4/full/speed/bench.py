"""Measure the unchanged eager and replay workers with identical, ordered prompts."""

from pathlib import Path
import argparse
import subprocess
import hashlib
import json
import statistics
from generate import single, split, REMOTE, WSL
from stage_files import ROOT, CACHE, SSH, PEER


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def select(mode):
    REMOTE[-1] = "full/worker.py" if mode == "eager" else "full/speed/entry.py"
    WSL[-2] = "worker.py" if mode == "eager" else "speed/entry.py"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance():
    paths = [
        "engine.py",
        "worker.py",
        "source.py",
        "experts.py",
        "expert.cu",
        "speed/entry.py",
        "speed/replay.py",
    ]
    values = {f: digest(ROOT / f) for f in paths + ["generate.py", "speed/bench.py"]}
    values["expert.cubin"] = digest(CACHE / "expert.cubin")
    data = subprocess.check_output(
        SSH + [f"cd {PEER}/full && sha256sum " + " ".join(paths + ["expert.cubin"])],
        text=True,
    )
    for line in data.splitlines():
        sha, path = line.split()
        require(values[path] == sha, path)
    return values


def execute(mode, placement, out):
    select(mode)
    source = provenance()
    reference = json.loads((ROOT / "validation.json").read_text())
    order = [0, 1, 2, 3, 3, 2, 0, 2, 3]
    tasks = [reference["tasks"][i] for i in order]
    if placement == "single":
        first = last = single(tasks)
    else:
        first, last = split(tasks)
    comparisons = []
    for idx, x, y in zip(order, first["results"], last["results"], strict=True):
        ref = reference["reference"]["results"][idx]
        comparisons.append(
            dict(
                prompt=idx,
                wire=x["boundary_sha256"] == y["boundary_sha256"],
                tokens=x["ids"] == y["ids"] == ref["ids"],
                logits=y["logits_sha256"] == ref["logits_sha256"],
            )
        )
    data = dict(
        mode=mode,
        placement=placement,
        order=order,
        first=first,
        last=last if placement != "single" else None,
        checks=comparisons,
        sha256=source,
    )
    out.write_text(json.dumps(data, indent=2))
    for item in comparisons:
        require(item["tokens"] and item["logits"] and item["wire"], item)
    for idx in (2, 3):
        rows = [v for i, v in zip(order, first["results"]) if i == idx]
        print(
            mode,
            placement,
            idx,
            [round(r["tps"], 2) for r in rows],
            "first token ms",
            statistics.median(r["first_ms"] for r in rows),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["eager", "replay"])
    p.add_argument("placement", choices=["single", "split"])
    p.add_argument("out", type=Path)
    a = p.parse_args()
    require(not a.out.exists(), "choose a fresh output path")
    execute(a.mode, a.placement, a.out)
