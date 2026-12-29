"""Verify the private lab overlays against the scripts installed on each host."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import sys

from checkout_lab import BASE, PINS, HOSTS, CACHE, remote, setup
from hf_lab import QUALIFY, SNAPSHOT


def paths(rank):
    if rank == 3:
        files = {
            p.name: p for p in (BASE.parents[1] / "draft.py", BASE.parent / "server.py")
        }
        names = "long_policy tail_policy horizon_worker branches horizon"
    else:
        files = {"experiment/qualify/deepseek41_remote.py": QUALIFY}
        names = (
            "hf_trial draft_cases hf_history hf_requests fast_index stable_index verify target "
            "forward replay long_lab long_cases proposal branch_lab tail_policy branches "
            "long_policy depths link_lab horizon_trial horizon"
        )
    files.update({name + ".py": BASE / (name + ".py") for name in names.split()})
    for _, sha, _ in PINS.values():
        archive = sha + ".pkg.tgz"
        files[archive] = CACHE / archive
    return files


def verify(rank, folder=None, shape=False, early=False, lens=False, single=False):
    local = paths(rank)
    if single and rank < 3:
        for name in ("lens_report", "hf_report", "branch_report", "tail_report"):
            local[name + ".py"] = BASE / (name + ".py")
    if lens:
        local["lens_wire.py"] = BASE / "lens_wire.py"
        if rank == 3:
            for name in (
                "horizon_worker.py",
                "horizon.py",
                "branches.py",
                "server.py",
                "draft.py",
            ):
                del local[name]
            local["lens_worker.py"] = BASE / "lens_worker.py"
            local["weights.sha256"] = BASE.parent / "weights.sha256"
        else:
            local["lens_trial.py"] = BASE / "lens_trial.py"
            local["fixed-lens.json"] = BASE / "hf-early" / "r0-branch.json"
    if early:
        if rank == 3:
            for name in ("horizon_worker.py", "horizon.py", "branches.py"):
                del local[name]
        else:
            local["early.py"] = BASE / "early.py"
    if shape:
        local.update(
            {
                "shape_trial.py": BASE / "shape_trial.py",
                "fixed-horizon.json": BASE / "hf-horizon" / "r0-branch.json",
            }
        )
    listing = remote(rank, setup(rank) + "sha256sum " + " ".join(local))
    hashes = {
        name: digest for digest, name in (line.split() for line in listing.splitlines())
    }
    for name, path in local.items():
        if folder is not None and (folder / (name + ".ran")).is_file():
            path = folder / (name + ".ran")
        if hashes[name] != sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"changed source on {HOSTS[rank]}: {name}")
    return HOSTS[rank], hashes


def record(folder, *, shape=False, early=False, lens=False, focus=False, single=False):
    lens = lens or focus or single
    if sum((shape, early, lens)) > 1:
        raise ValueError("choose a single workload")
    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        hosts = dict(
            pool.map(
                lambda i: verify(i, folder, shape, early, lens, single),
                range(3 if shape else 4),
            )
        )
    sources = dict(
        pins=PINS,
        checkpoint=SNAPSHOT.split("/")[-1],
        hosts=hosts,
        launch="hf_lab.py worker --single / hf_lab.py recipelate"
        if single
        else "hf_lab.py worker --focus / hf_lab.py recipefocus"
        if focus
        else "hf_lab.py worker --lens / hf_lab.py recipelens"
        if lens
        else "hf_lab.py recipeshape"
        if shape
        else "hf_lab.py worker --tune / hf_lab.py recipeearly"
        if early
        else "hf_lab.py worker --tune --horizon / hf_lab.py recipehorizon",
    )
    dest = folder / "sources.json"
    data = json.dumps(sources, indent=2) + "\n"
    if dest.exists() and dest.read_text() != data:
        raise ValueError("this run already has different source hashes")
    dest.write_text(data)
    print("Verified", len(hosts), "hosts")


if __name__ == "__main__":
    record(
        BASE / sys.argv[1],
        shape="--shape" in sys.argv,
        early="--early" in sys.argv,
        lens="--lens" in sys.argv,
        focus="--focus" in sys.argv,
        single="--single" in sys.argv,
    )
