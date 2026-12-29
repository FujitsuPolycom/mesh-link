"""Replay the staged workstation experiment on rtx5090-host and rtx4080s-host."""

import argparse
from pathlib import Path
import re
import subprocess as sp
import sys

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("name", help="new basename for local results")
parser.add_argument("--tune", action="store_true")
args = parser.parse_args()
if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
    parser.error("invalid name")
gpu, link, log = [
    root / f"{args.name}-{kind}" for kind in ("gpu.json", "link.json", "run.log")
]
if any(path.exists() for path in (gpu, link, log)):
    parser.error("choose a new name")


def stage(cache, pattern):
    path = cache.read_text().strip()
    if not re.fullmatch(pattern + r"[.][a-zA-Z0-9]{10}", path):
        raise ValueError(path)
    return path


d = stage(root / "cache/peer.txt", "/var/tmp/nvme/dspark-test")
p = stage(root.parent / "qwen4/cache/peer.txt", "/var/tmp/models/mesh-qwen4")
py = "/opt/python/cpython-3.12/bin/python3.12"
pkg = "/opt/venvs/hyperflare/lib/python3.12/site-packages"
sp.run(
    [
        "wsl",
        "-d",
        "Ubuntu",
        "-e",
        "bash",
        "-lc",
        "LIBRARY_PATH=/usr/lib/wsl/lib ~/.cargo/bin/cargo build --locked --offline --release",
    ],
    cwd=root,
    check=True,
)
sp.run(
    [
        "ssh",
        "rtx4080s-host",
        "test $(findmnt -no SOURCE -T $(realpath /var/tmp)) = /dev/mapper/pve-root && lsblk -sno NAME /dev/mapper/pve-root | grep -q nvme",
    ],
    check=True,
)
sp.run(
    [
        "scp",
        "-q",
        root / "draft.py",
        root / "wire.py",
        root / "weights.sha256",
        f"rtx5090-host:{d}/",
    ],
    check=True,
)
script = f"""set -eu
cd {d}
for path in model artifacts artifacts/triton artifacts/cuda artifacts/torch; do
    mkdir -p $path
    test "$(findmnt -no SOURCE,FSTYPE -T "$(realpath $path)")" = "/dev/md127 xfs"
done
lsblk -srno NAME,TYPE /dev/md127 | awk '$2=="disk" {{n++; if ($1 !~ /^nvme/) exit 1}} END {{if(n!=4)exit 1}}'
test "$(findmnt -no SOURCE -T "$(realpath {p})")" = /dev/nvme5n1p1
test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -gt 14000
(cd model && sha256sum -c ../weights.sha256)
export B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1 PKG_CONFIG_PATH=$PWD/headers/usr/lib/x86_64-linux-gnu/pkgconfig PKG_CONFIG_SYSROOT_DIR=$PWD/headers CPATH=$PWD/headers/usr/include
export PYTHONPATH=$PWD/:{p}/recipes:{p}/core:{p}/fi/flashinfer/experimental/b12x/_compat:{p}/fi:{pkg}:{pkg}/nvidia_cutlass_dsl/dsl_packages
export TRITON_CACHE_DIR=$PWD/artifacts/triton CUDA_CACHE_PATH=$PWD/artifacts/cuda XDG_CACHE_HOME=$PWD/artifacts TORCH_EXTENSIONS_DIR=$PWD/artifacts/torch FLASHINFER_WORKSPACE_BASE=$PWD/artifacts
exec {py} -Bu draft.py {"--tune" if args.tune else ""} --wire
"""
with (
    log.open("x") as f,
    sp.Popen(
        ["ssh", "-T", "rtx5090-host", "bash -s"],
        stdin=sp.PIPE,
        stdout=sp.PIPE,
        stderr=sp.STDOUT,
    ) as runner,
):
    runner.stdin.write(script.encode())
    runner.stdin.close()
    ok = False
    for raw in runner.stdout:
        line = raw.decode(errors="replace").strip()
        print(line, flush=True)
        print(line, file=f, flush=True)
        if re.fullmatch(r"PORT [0-9]+", line):
            sp.run(
                [
                    sys.executable,
                    "-B",
                    root / "peer.py",
                    line.split()[1],
                    link,
                    "--lookup",
                ],
                check=True,
                stderr=f,
            )
        if line == "wire passed":
            ok = True
    if runner.wait() != 0 or not ok or not link.exists():
        raise RuntimeError("incomplete experiment")
sp.run(["scp", "-q", f"rtx5090-host:{d}/gpu.json", gpu], check=True)
