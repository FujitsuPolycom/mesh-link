"""Drive the live receiver over the 1 GbE LAN. Only control traffic uses SSH."""

import json
from pathlib import Path
import re
import subprocess as sp
import sys

from measure import CACHE, ROOT, LOCAL, PEER, SSH, analyze, check, sha

PYTHON = "/opt/venvs/b12x/bin/python"


def main():
    out = Path(sys.argv[1])
    check(not out.exists(), "choose a fresh output")
    d = (CACHE / "peer.txt").read_text().strip()
    check(
        re.fullmatch(r"/var/tmp/models/mesh-qwen4\.[a-zA-Z0-9]{10}", d),
        "invalid remote path",
    )
    files = [ROOT / x for x in ("probe.py", "measure.py", "receive.py")]
    sp.run(["scp", "-q", *files, "rtx5090-host:" + d + "/"], check=True)
    remote = sp.check_output(
        SSH
        + [
            "cd",
            d,
            "&&",
            "sha256sum",
            "frames/*.bf16",
            "layer20.safetensors",
            *[f.name for f in files],
        ],
        text=True,
    )
    for line in remote.splitlines():
        h, path = line.split()
        check(sha((ROOT if path.endswith(".py") else CACHE) / path) == h, path)
    cmd = SSH + [
        "cd",
        d,
        "&&",
        "export",
        f"CPATH={d}/headers/usr/include/python3.13:{d}/headers/usr/include/x86_64-linux-gnu:{d}/headers/usr/include",
        f"PYTHONPATH={d}/recipes:{d}/core:{d}/fi/flashinfer/experimental/b12x/_compat:{d}/fi",
        f"TRITON_CACHE_DIR={d}/artifacts/triton",
        f"CUDA_CACHE_PATH={d}/artifacts/cuda",
        f"XDG_CACHE_HOME={d}/artifacts",
        "&&",
        PYTHON,
        "-Bu",
        "receive.py",
        PEER,
        LOCAL,
    ]
    exe = ROOT / "target/release/mesh-carry.exe"
    with sp.Popen(cmd, stdout=sp.PIPE, text=True) as p:
        try:
            line = p.stdout.readline().strip()
            check(re.fullmatch(r"PORT [0-9]+", line), f"listener failed: {line}")
            result = sp.run(
                [exe, "send:" + line.split()[1], LOCAL, PEER],
                cwd=CACHE / "frames",
                text=True,
                stdout=sp.PIPE,
                timeout=180,
            )
            check(result.returncode == 0, "sender failed")
            tail, _ = p.communicate(timeout=30)
            check(p.returncode == 0, "receiver failed")
        finally:
            if p.poll() is None:
                p.kill()
    details = json.loads(tail)
    stats = analyze(result.stdout, live=True)
    check(stats["verified_including_warmups"] == details["verified"], "short run")
    stats["receiver"] = details
    stats["direction"] = "workstation -> rtx5090-host, including consumer and output retention"
    stats["sha256"] = {
        x.relative_to(ROOT.parent).as_posix(): sha(x)
        for x in [
            *files,
            exe,
            ROOT / "live.py",
            ROOT / "src/main.rs",
            ROOT.parent / "native/src/lib.rs",
            ROOT.parent / "native/src/cuda.rs",
        ]
    }
    stats["peer_sha256"] = dict(
        (line.split()[1], line.split()[0]) for line in remote.splitlines()
    )
    with out.open("x") as f:
        json.dump(stats, f)


if __name__ == "__main__":
    main()
