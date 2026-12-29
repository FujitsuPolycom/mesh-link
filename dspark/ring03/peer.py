"""Run the 1214 worker from the existing isolated rtx5090-host staging area."""

from pathlib import Path
import subprocess as sp
from cluster import root
import re
import sys


def staged(file: Path, prefix: str):
    d = file.read_text().strip()
    if not re.fullmatch(re.escape(prefix) + r"[.][A-Za-z0-9]{10}", d):
        raise ValueError("invalid staging path")
    return d


d = staged(root.parent / "cache/peer.txt", "/var/tmp/nvme/dspark-test")
p = staged(root.parent.parent / "qwen4/cache/peer.txt", "/var/tmp/models/mesh-qwen4")
pkg = "/opt/venvs/hyperflare/lib/python3.12/site-packages"
py = "/opt/python/cpython-3.12/bin/python3.12"
sp.run(
    [
        "scp",
        "-q",
        root.parent / "draft.py",
        root / "server.py",
        root / "tp3/tail_policy.py",
        root / "tp3/long_policy.py",
        root / "weights.sha256",
        f"rtx5090-host:{d}/ring03/",
    ],
    check=True,
)
script = f"""set -eu
cd {d}
for path in ring03/model artifacts artifacts/cuda artifacts/triton artifacts/torch; do
  test "$(findmnt -no SOURCE,FSTYPE -T "$(realpath -e "$path")")" = "/dev/md127 xfs"
done
lsblk -srno NAME,TYPE /dev/md127 | awk '$2=="disk" {{n++; if ($1 !~ /^nvme/) exit 1}} END {{if(n!=4)exit 1}}'
test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -gt 14000
(cd ring03/model && sha256sum -c ../weights.sha256)
export B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1 PKG_CONFIG_PATH=$PWD/headers/usr/lib/x86_64-linux-gnu/pkgconfig PKG_CONFIG_SYSROOT_DIR=$PWD/headers CPATH=$PWD/headers/usr/include
export PYTHONPATH=$PWD/ring03/:{p}/recipes:{p}/core:{p}/fi/flashinfer/experimental/b12x/_compat:{p}/fi:{pkg}:{pkg}/nvidia_cutlass_dsl/dsl_packages
export TRITON_CACHE_DIR=$PWD/artifacts/triton CUDA_CACHE_PATH=$PWD/artifacts/cuda XDG_CACHE_HOME=$PWD/artifacts TORCH_EXTENSIONS_DIR=$PWD/artifacts/torch FLASHINFER_WORKSPACE_BASE=$PWD/artifacts
cd ring03
exec {py} -Bu server.py --tune {"--seven" if "--seven" in sys.argv else ""} {"--dual" if "--dual" in sys.argv else ""} {"--pair" if "--pair" in sys.argv else ""} {"--tree" if "--tree" in sys.argv else ""} {"--coupled" if "--coupled" in sys.argv else ""} {"--long" if "--long" in sys.argv else ""}
"""
sp.run(["ssh", "-T", "rtx5090-host", "bash -s"], input=script.encode(), check=True)
