"""Run an isolated three-rank eager test on Sparks 1, 2 and 3."""

import json
import re
import subprocess as sp
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
from cluster import ssh  # noqa: E402

dirs = json.loads((root.parent.parent / "cache/tp3paths.json").read_text())


def go(i):
    d = dirs[i]
    assert re.fullmatch(r"/var/tmp/dspark3\.[a-zA-Z0-9]{10}", d)
    rank = i + 1
    cmd = sys.argv[1]
    if cmd == "status":
        return ssh(
            rank,
            f"cd {d} && tail -7 native.log && free -g|head -2; test ! -f native.exit || cat native.exit",
        )
    if cmd == "stop":
        return ssh(
            rank,
            f"""cd {d} && pid=$(cat native.pid) && if test "$(readlink /proc/$pid/cwd)" = "$PWD" && grep -q verify.py /proc/$pid/cmdline; then kill -TERM $pid; fi""",
        )
    assert cmd in [
        "transport",
        "verify",
        "probe",
        "load",
        "replay",
        "suite",
        "pair",
        "depth",
        "reads",
        "branch",
        "confidence",
        "holdout",
        "shared",
        "link",
        "tail",
        "long",
        "repeat",
        "stable",
        "canonical",
        "fastproof",
        "fastlive",
    ]
    sp.run(["scp", "-q", *root.glob("*.py"), f"spark-{rank}:{d}/"], check=True)
    if cmd in ("repeat", "stable"):
        sp.run(
            [
                "scp",
                "-q",
                root / "long-test" / "r0-branch.json",
                f"spark-{rank}:{d}/fixed-long.json",
            ],
            check=True,
        )
    if cmd == "fastproof":
        sp.run(
            [
                "scp",
                "-q",
                root / "canonical-test" / "r0-branch.json",
                f"spark-{rank}:{d}/fixed-canonical.json",
            ],
            check=True,
        )
    read_ahead = int("--read-ahead" in sys.argv[2:])
    script = f"""set -eu
cd {d}
if test -e native.pid && test "$(readlink /proc/$(cat native.pid)/cwd || true)" = "$PWD"; then echo 'existing test'; exit 1; fi
mkdir -p artifacts
for p in artifacts /var/tmp/checkpoints/deepseek-ai--DeepSeek-V4.1-Flash-1214/8108c1f477ea07125394e8be834696f6f9b13cfe; do
 test "$(findmnt -no SOURCE,FSTYPE -T "$(realpath -e "$p")")" = "/dev/nvme0n1p2 ext4"
done
export PYTHONPATH=$PWD/recipes:$PWD/core:$PWD/fi/flashinfer/experimental/b12x/_compat:$PWD/fi
export XDG_CACHE_HOME=$PWD/artifacts TRITON_CACHE_DIR=$PWD/artifacts/triton CUDA_CACHE_PATH=$PWD/artifacts/cuda FLASHINFER_WORKSPACE_BASE=$PWD/artifacts TORCHINDUCTOR_CACHE_DIR=$PWD/artifacts/inductor
export DSPARK_LAB_READ_AHEAD={read_ahead}
export OMP_NUM_THREADS=4 GLOO_SOCKET_IFNAME=sr-control B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1
rm -f native.exit
nohup bash -c 'echo $$ > wrapper.pid; /opt/venvs/gb10/bin/python -Bu verify.py {i} {cmd} & pid=$!; echo $pid > native.pid; wait $pid; echo $? > native.exit' > native.log 2>&1 </dev/null &
echo $!
"""
    return ssh(rank, "tr -d '\\r' | bash -s", script)


with ThreadPoolExecutor(3) as pool:
    for i, item in enumerate(pool.map(go, range(3))):
        print(i, item)
