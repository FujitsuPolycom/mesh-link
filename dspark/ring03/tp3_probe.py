"""Coordinate the same pinned recipe on three Spark GPUs after staging its archives."""

import json
import sys
import subprocess as sp
from concurrent.futures import ThreadPoolExecutor
from cluster import root, ssh

suffix = "-feedback" if "--feedback" in sys.argv else ""
dirs = json.loads((root.parent / "cache/tp3paths.json").read_text())


def run(rank):
    host = rank + 1
    d = dirs[rank]
    assert d.startswith("/var/tmp/dspark3.") and d.split(".")[-1].isalnum()
    if sys.argv[1] == "launch":
        sp.run(
            ["scp", "-q", root / "tp3_load.py", f"spark-{host}:{d}/tp3_load.py"],
            check=True,
        )
        cmd = f"""set -eu
cd {d}
mkdir -p artifacts
for p in artifacts /var/tmp/checkpoints/deepseek-ai--DeepSeek-V4.1-Flash-1214/8108c1f477ea07125394e8be834696f6f9b13cfe; do
  test "$(findmnt -no SOURCE,FSTYPE -T "$(realpath -e "$p")")" = "/dev/nvme0n1p2 ext4"
done
test ! -e release{suffix}
export PYTHONPATH=$PWD/recipes:$PWD/core:$PWD/fi/flashinfer/experimental/b12x/_compat:$PWD/fi
export XDG_CACHE_HOME=$PWD/artifacts CUDA_CACHE_PATH=$PWD/artifacts/cuda TRITON_CACHE_DIR=$PWD/artifacts/triton FLASHINFER_WORKSPACE_BASE=$PWD/artifacts TORCHINDUCTOR_CACHE_DIR=$PWD/artifacts/inductor
export OMP_NUM_THREADS=4
nohup /opt/venvs/gb10/bin/python -Bu tp3_load.py {rank} {"--feedback" if suffix else ""} > load{suffix}.log 2>&1 </dev/null &
echo $! > load.pid
cat load.pid
"""
        return ssh(host, "tr -d '\\r' | bash -s", cmd)
    if sys.argv[1] == "release":
        return ssh(
            host, f"cd {d} && test -f loaded{suffix}.json && touch release{suffix}"
        )
    if sys.argv[1] == "collect":
        path = root / "routes" / f"tp3{suffix}-r{rank}.json"
        sp.run(
            ["scp", "-q", f"spark-{host}:{d}/loaded{suffix}.json", path], check=True
        )
        return str(path)
    return ssh(host, f"cd {d} && tail -5 load{suffix}.log && free -g | head -2")


with ThreadPoolExecutor(3) as pool:
    for i, item in enumerate(pool.map(run, range(3))):
        print(i, item)
