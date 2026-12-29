"""Stream stage files directly onto local NVMe and verify the SSH job completed."""

from pathlib import Path
import os
import subprocess as sp
import sys
import re

ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parent / "cache"
PEER = (CACHE / "peer.txt").read_text().strip()
if not re.fullmatch(r"/var/tmp/models/mesh-qwen4\.[a-zA-Z0-9]{10}", PEER):
    raise RuntimeError(PEER)
SSH = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=6", "rtx5090-host"]
PY = "/opt/venvs/b12x/bin/python"
RANGES = ((20, 27), (27, 35), (35, 40))


def save(lo, hi):
    if (lo, hi) not in RANGES:
        raise ValueError("unsupported layer range")
    path = CACHE / f"qwen-{lo}-{hi}.bin"
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as out:
        sp.run(
            SSH + [f"cd {PEER} && {PY} -B full/pack.py {lo} {hi}"],
            stdout=out,
            check=True,
        )
    os.replace(tmp, path)
    print(path.name, path.stat().st_size, flush=True)


if __name__ == "__main__":
    save(int(sys.argv[1]), int(sys.argv[2]))
