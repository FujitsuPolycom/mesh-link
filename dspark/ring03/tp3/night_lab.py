"""Start or check the one-night lab run. Remote timeouts outlive workstation."""

import datetime as dt
import json
import re
import subprocess as sp
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(__file__).resolve().parent
cache = root.parent.parent / "cache"
state = root / "night-20261218"
state.mkdir(exist_ok=True)
manifest = state / "hosts.json"
hosts = ["rtx5090-host", "spark-0", "spark-1", "spark-2"]
end = int(dt.datetime.fromisoformat("2026-12-19T05:45:00-06:00").timestamp())


def remote(h, cmd):
    return sp.check_output(
        [
            "ssh",
            "-T",
            "-oBatchMode=yes",
            "-oConnectTimeout=7",
            "-oStrictHostKeyChecking=yes",
            h,
            "tr -d '\\r' | bash -se",
        ],
        input=cmd,
        text=True,
        timeout=55,
    ).strip()


def staged(path, prefix):
    name = path.read_text().strip()
    assert re.fullmatch(re.escape(prefix) + r"\.[a-zA-Z0-9]{10}", name)
    return name


def stage():
    d = staged(cache / "peer.txt", "/var/tmp/nvme/dspark-test")
    p = staged(
        root.parent.parent.parent / "qwen4/cache/peer.txt", "/var/tmp/models/mesh-qwen4"
    )
    dirs = [d] + json.loads((cache / "tp3paths.json").read_text())
    for path in dirs[1:]:
        assert re.fullmatch(r"/var/tmp/dspark3\.[a-zA-Z0-9]{10}", path)
    doc = {"deadline": end, "archive": p, "hosts": {}}
    for h, base in zip(hosts, dirs, strict=True):
        work = remote(h, f"mktemp -d {base}/night.XXXXXXXXXX")
        assert re.fullmatch(re.escape(base) + r"/night\.[a-zA-Z0-9]{10}", work)
        doc["hosts"][h] = [base, work]
    manifest.write_text(json.dumps(doc, indent=2))
    return doc


def launch(i):
    h = hosts[i]
    base, work = doc["hosts"][h]
    p = doc["archive"]
    if not i:
        files = [
            root.parent / "server.py",
            root.parent.parent / "draft.py",
            root.parent / "weights.sha256",
        ]
        pkg = "/opt/venvs/hyperflare/lib/python3.12/site-packages"
        py = "/opt/python/cpython-3.12/bin/python3.12"
        check = f"""test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -gt 16000
test "$(findmnt -no SOURCE -T "$(realpath {p})")" = /dev/nvme5n1p1
lsblk -srno NAME,TYPE /dev/md127 | awk '$2=="disk" {{n++; if ($1 !~ /^nvme/) exit 1}} END {{if(n!=4)exit 1}}'
ln -s {base}/ring03/model model
export PKG_CONFIG_PATH={base}/headers/usr/lib/x86_64-linux-gnu/pkgconfig PKG_CONFIG_SYSROOT_DIR={base}/headers CPATH={base}/headers/usr/include
export PYTHONPATH=$PWD:{p}/recipes:{p}/core:{p}/fi/flashinfer/experimental/b12x/_compat:{p}/fi:{pkg}:{pkg}/nvidia_cutlass_dsl/dsl_packages
"""
        command = f"set -e; (cd model && sha256sum -c ../weights.sha256); exec {py} -Bu server.py --tune --seven --soak"
        model = "model"
        device = "/dev/md127 xfs"
    else:
        files = [
            root / x
            for x in [
                "target.py",
                "forward.py",
                "replay.py",
                "verify.py",
                "generate.py",
                "proposal.py",
                "paired.py",
                "overnight.py",
            ]
        ]
        check = f"""test "$(awk '/MemAvailable:/{{print $2}}' /proc/meminfo)" -gt 110000000
test -z "$(sudo -n docker ps -q)"
export PYTHONPATH=$PWD:{base}/recipes:{base}/core:{base}/fi/flashinfer/experimental/b12x/_compat:{base}/fi
export GLOO_SOCKET_IFNAME=sr-control
"""
        command = (
            f"exec /opt/venvs/gb10/bin/python -Bu verify.py {i - 1} soak"
        )
        model = "/var/tmp/checkpoints/deepseek-ai--DeepSeek-V4.1-Flash-1214/8108c1f477ea07125394e8be834696f6f9b13cfe"
        device = "/dev/nvme0n1p2 ext4"
    sp.run(["scp", "-q", *files, h + ":" + work + "/"], check=True)
    script = f"""set -eu
cd {work}
test ! -e launch.pid
{check}
for path in . {model} {base}/artifacts; do test "$(findmnt -no SOURCE,FSTYPE -T "$(realpath -e "$path")")" = "{device}"; done
export XDG_CACHE_HOME={base}/artifacts
export B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1 OMP_NUM_THREADS=4
export CUDA_CACHE_PATH=$XDG_CACHE_HOME/cuda TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton FLASHINFER_WORKSPACE_BASE=$XDG_CACHE_HOME TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor TORCH_EXTENSIONS_DIR=$XDG_CACHE_HOME/torch
export END_AT={end - 300}
seconds=$(({end}-$(date +%s)-30))
test $seconds -gt 600
sha256sum *.py > source.sha256
nohup bash -c 'timeout -k 15s "$1" bash -c "$2" & worker=$!; echo $worker > timeout.pid; wait $worker; rc=$?; echo $rc > exit.tmp; mv exit.tmp exit.code; exit $rc' night "$seconds" '{command}' >run.log 2>&1 </dev/null &
echo $! > launch.pid
echo $(hostname) $(cat launch.pid) $seconds
"""
    print(remote(h, script), flush=True)


def show(i):
    host = hosts[i]
    base, work = doc["hosts"][host]
    assert re.fullmatch(
        r"/(?:mnt/optane-raid0/dspark-test|var/tmp/dspark3)\.[a-zA-Z0-9]{10}/night\.[a-zA-Z0-9]{10}",
        work,
    )
    if op == "stop":
        cmd = """if test -s timeout.pid && ! test -e exit.code; then
 pid=$(cat timeout.pid)
 test "$(readlink /proc/$pid/cwd)" = "$PWD" && test "$(cat /proc/$pid/comm)" = timeout && kill -TERM "$pid"
fi"""
    else:
        cmd = """hostname; tail -4 run.log 2>/dev/null || true; if test -e exit.code; then echo exit=$(cat exit.code); fi
if test -e summary.json; then cat summary.json; fi"""
    return remote(host, f"cd {work}\n" + cmd)


if __name__ == "__main__":
    op = sys.argv[1]
    if op == "peer":
        if manifest.exists():
            raise FileExistsError(manifest)
        doc = stage()
        launch(0)
    else:
        doc = json.loads(manifest.read_text())
        with ThreadPoolExecutor(4) as pool:
            if op == "sparks":
                list(pool.map(launch, range(1, 4)))
            else:
                for item in pool.map(show, range(4)):
                    print(item)
