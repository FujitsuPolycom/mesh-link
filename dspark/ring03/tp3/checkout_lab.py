"""Stage pinned source archives on the isolated NVMe development hosts."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import re
import subprocess as sp
import sys

BASE = Path(__file__).resolve().parent
WORKSPACE = BASE.parents[3]
CACHE = BASE.parents[1] / "cache"
PINS = {
    "core": (
        "hyperflare-inference",
        "651d2b7649897f4ef70189920a0543776d79b63e",
        "ignition",
    ),
    "recipes": (
        "hyperflare-recipes",
        "1c4b9e62b105b7f25b3274f0e0aaf6730211e175",
        "hyperflare_recipes",
    ),
    "fi": ("flashinfer", "99b0b71dd7c8280188570d60eb26527c5fb67bed", "flashinfer"),
}
HOMES = json.loads((CACHE / "tp3paths.json").read_text()) + [
    (CACHE / "peer.txt").read_text().strip()
]
HOSTS = ("spark-0", "spark-1", "spark-2", "rtx5090-host")
for i, home in enumerate(HOMES):
    prefix = r"/var/tmp/dspark3" if i < 3 else "/var/tmp/nvme/dspark-test"
    assert re.fullmatch(prefix + r"\.[A-Za-z0-9]{10}", home)
DIRS = [d + "/hf-651d2b76-1c4b9e62-99b0b71d" for d in HOMES]


def remote(i, script, timeout=110):
    return (
        sp.check_output(
            [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=5",
                HOSTS[i],
                "bash -s",
            ],
            input=("set -eu\n" + script + "\n").encode(),
            timeout=timeout,
        )
        .decode()
        .strip()
    )


def archives():
    for folder, (repo, sha, package) in PINS.items():
        path = WORKSPACE / "post-split" / ("mesh-" + repo)
        archive = CACHE / (sha + ".pkg.tgz")
        if not archive.exists():
            sp.run(
                [
                    "git",
                    "-C",
                    path,
                    "archive",
                    "--format=tar.gz",
                    "--prefix=" + folder + "/",
                    "--output",
                    archive.with_suffix(".part"),
                    sha,
                    package,
                    *(
                        ["_flashinfer_device_constants.py", "_flashinfer_filelock.py"]
                        if folder == "fi"
                        else []
                    ),
                ],
                check=True,
            )
            archive.with_suffix(".part").replace(archive)


def setup(i):
    src = "/dev/nvme0n1p2 ext4" if i < 3 else "/dev/md127 xfs"
    return f"""cd {HOMES[i]}
test "$(findmnt -no SOURCE,FSTYPE -T "$(realpath -e .)")" = "{src}"
mkdir -p {DIRS[i]}
cd {DIRS[i]}
test "$(realpath -e .)" = "$PWD"
test "$(findmnt -no SOURCE,FSTYPE -T "$PWD")" = "{src}"
mkdir -p artifacts
export XDG_CACHE_HOME=$PWD/artifacts TRITON_CACHE_DIR=$PWD/artifacts/triton CUDA_CACHE_PATH=$PWD/artifacts/cuda FLASHINFER_WORKSPACE_BASE=$PWD/artifacts TORCHINDUCTOR_CACHE_DIR=$PWD/artifacts/inductor TORCH_EXTENSIONS_DIR=$PWD/artifacts/torch
export PYTHONPATH=$PWD/recipes:$PWD/core:$PWD/fi/flashinfer/experimental/b12x/_compat:$PWD/fi
export OMP_NUM_THREADS=4 GLOO_SOCKET_IFNAME=sr-control
"""


def stage(i):
    remote(i, setup(i))
    for folder, (_, sha, package) in PINS.items():
        if (
            remote(i, setup(i) + f"test -f {folder}/.pkg-{sha} && echo present || true")
            == "present"
        ):
            continue
        sp.run(
            ["scp", "-q", CACHE / (sha + ".pkg.tgz"), f"{HOSTS[i]}:{DIRS[i]}/"],
            check=True,
        )
        remote(
            i,
            setup(i)
            + f"tar xzf {sha}.pkg.tgz; test -d {folder}/{package}; touch {folder}/.pkg-{sha}",
        )
    return HOSTS[i], DIRS[i]


def check(i):
    script = (
        "/opt/venvs/gb10/bin/python"
        if i < 3
        else "/opt/python/cpython-3.12/bin/python3.12"
    )
    env = setup(i)
    if i == 3:
        pkg = "/opt/venvs/hyperflare/lib/python3.12/site-packages"
        env += f"export PYTHONPATH=$PYTHONPATH:{pkg}:{pkg}/nvidia_cutlass_dsl/dsl_packages\n"
    code = """from pathlib import Path
import ignition,hyperflare_recipes,b12x,torch
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoder
from b12x.comm import roce
for module in (ignition,hyperflare_recipes,b12x,roce):
    path=Path(module.__file__).resolve()
    assert path.is_relative_to(Path.cwd()),path
    print(path.relative_to(Path.cwd()))
print(torch.__version__)
"""
    return HOSTS[i], remote(i, env + script + " -B -c '" + code + "'")


if __name__ == "__main__":
    if sys.argv[1] == "stage":
        archives()
    with ThreadPoolExecutor(4) as workers:
        for result in workers.map(stage if sys.argv[1] == "stage" else check, range(4)):
            print(result, flush=True)
