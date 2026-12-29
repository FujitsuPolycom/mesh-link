"""Launch the opt-in recipe qualification driver in versioned lab directories."""

import subprocess as sp
import sys
from concurrent.futures import ThreadPoolExecutor
from checkout_lab import BASE, DIRS, HOSTS, HOMES, WORKSPACE, remote, setup
from hf_requests import COMPARISONS, ENCODER_TRIALS

QUALIFY = WORKSPACE / "post-split/mesh-hyperflare-recipes/qualify/deepseek41_remote.py"
SNAPSHOT = "/var/tmp/checkpoints/deepseek-ai--DeepSeek-V4.1-Flash-1214/8108c1f477ea07125394e8be834696f6f9b13cfe"


def rank(i, cmd):
    if cmd == "status":
        return remote(
            i,
            setup(i)
            + "tail -6 native.log; if test -f native.exit; then cat native.exit; fi",
        )
    if cmd in ("collect", "controls", "lens-collect"):
        if (
            remote(i, setup(i) + "if test -e native.exit; then echo finished; fi")
            != "finished"
        ):
            raise RuntimeError(
                f"{HOSTS[i]} has not exited yet. Wait for the process to close before collection."
            )
        dest = BASE / sys.argv[2]
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("native.log", "native.exit", "branch.json"):
            sp.run(
                ["scp", "-q", f"{HOSTS[i]}:{DIRS[i]}/{name}", dest / f"r{i}-{name}"],
                check=True,
            )
        if i == 0 and cmd in ("collect", "lens-collect"):
            journal = "lens-worker.json" if cmd == "lens-collect" else "tree-steps.json"
            sp.run(
                [
                    "scp",
                    "-q",
                    f"{HOSTS[3]}:{DIRS[3]}/{journal}",
                    dest / "peer.json",
                ],
                check=True,
            )
        return "collected"
    if cmd not in (
        "transport",
        "recipe",
        "recipecheck",
        "recipeprompt",
        "recipewide",
        *COMPARISONS,
        *ENCODER_TRIALS,
        "recipedraft",
        "recipehorizon",
        "recipeshape",
        "recipeearly",
        "recipelens",
        "recipefocus",
        "recipelate",
        "recipeapi",
    ):
        raise ValueError(cmd)
    remote(
        i,
        setup(i)
        + f"""
if test -e native.pid && test "$(readlink /proc/$(cat native.pid)/cwd || true)" = "$PWD"; then exit 1; fi
for p in artifacts {SNAPSHOT} /opt/venvs/gb10; do
    test "$(findmnt -no SOURCE,FSTYPE -T "$(realpath -e "$p")")" = "/dev/nvme0n1p2 ext4"
done
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir -p experiment/qualify
""",
    )
    sp.run(["scp", "-q", *BASE.glob("*.py"), f"{HOSTS[i]}:{DIRS[i]}/"], check=True)
    if cmd in ("recipelens", "recipefocus", "recipelate"):
        sp.run(
            [
                "scp",
                "-q",
                BASE / "hf-early" / "r0-branch.json",
                f"{HOSTS[i]}:{DIRS[i]}/fixed-lens.json",
            ],
            check=True,
        )
    if cmd == "recipeshape":
        sp.run(
            [
                "scp",
                "-q",
                BASE / "hf-horizon" / "r0-branch.json",
                f"{HOSTS[i]}:{DIRS[i]}/fixed-horizon.json",
            ],
            check=True,
        )
    if cmd != "transport":
        sp.run(
            ["scp", "-q", QUALIFY, f"{HOSTS[i]}:{DIRS[i]}/experiment/qualify/"],
            check=True,
        )
    return remote(
        i,
        setup(i)
        + f"""
export PYTHONPATH=$PWD/experiment:$PYTHONPATH
export B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1
umask 077
rm -f native.exit
nohup bash -c 'echo $$ > wrapper.pid; /opt/venvs/gb10/bin/python -Bu verify.py {i} {cmd} & pid=$!; echo $pid > native.pid; wait $pid; echo $? > native.exit' >native.log 2>&1 </dev/null &
echo $!
""",
    )


def worker(
    *,
    tune=False,
    output=None,
    horizon=False,
    lens=False,
    focus=False,
    single=False,
    resident=False,
):
    lens = lens or focus or single
    if lens and (horizon or tune):
        raise ValueError("the readout worker uses the frozen head only")
    d = DIRS[3]
    if resident:
        if horizon or lens:
            raise ValueError("the resident worker requires ordinary seven-token drafts")
        remote(
            3,
            setup(3)
            + """
if test -f draft.pid && test "$(readlink /proc/$(cat draft.pid)/cwd || true)" = "$PWD"; then exit 1; fi
test -z "$(ss -ltnH 'sport = :29858')"
""",
        )
    sp.run(
        [
            "scp",
            "-q",
            BASE.parents[1] / "draft.py",
            BASE.parent / "server.py",
            BASE.parent / "weights.sha256",
            BASE / "tail_policy.py",
            BASE / "long_policy.py",
            *([BASE / "lens_worker.py", BASE / "lens_wire.py"] if lens else []),
            *(
                [BASE / "horizon_worker.py", BASE / "horizon.py", BASE / "branches.py"]
                if horizon
                else []
            ),
            f"rtx5090-host:{d}/",
        ],
        check=True,
    )
    pkg = "/opt/venvs/hyperflare/lib/python3.12/site-packages"
    py = "/opt/python/cpython-3.12/bin/python3.12"
    script = (
        setup(3)
        + f"""
export PYTHONPATH=$PYTHONPATH:{pkg}:{pkg}/nvidia_cutlass_dsl/dsl_packages
export PKG_CONFIG_PATH={HOMES[3]}/headers/usr/lib/x86_64-linux-gnu/pkgconfig PKG_CONFIG_SYSROOT_DIR={HOMES[3]}/headers CPATH={HOMES[3]}/headers/usr/include
if test ! -e model; then ln -s {HOMES[3]}/ring03/model model; fi
for path in model artifacts; do
 test "$(findmnt -no SOURCE,FSTYPE -T "$(realpath -e "$path")")" = "/dev/md127 xfs"
done
lsblk -srno NAME,TYPE /dev/md127 | awk '$2=="disk" {{n++; if ($1 !~ /^nvme/) exit 1}} END {{if(n!=4)exit 1}}'
test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -gt 14000
(cd model && sha256sum -c ../weights.sha256)
export B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1
echo $$ > draft.pid
exec {py} -Bu {"lens_worker.py" if lens else "horizon_worker.py" if horizon else "server.py"} {"--single" if single else "--focus" if focus else ""} {"--tune" if tune else ""} --seven --tree --coupled --long --active-row
"""
    )
    if resident:
        env, command = script.split("echo $$ > draft.pid\nexec ", 1)
        return remote(
            3,
            env
            + "umask 077\nnohup "
            + command.strip()
            + " --resident >draft-api.log 2>&1 </dev/null &\necho $! >draft.pid; echo $!",
        )
    sp.run(
        ["ssh", "-T", "rtx5090-host", "bash -s"],
        input=("set -eu\n" + script).encode(),
        stdout=output,
        check=True,
    )


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")
    if sys.argv[1] == "api-worker":
        print(worker(tune=True, resident=True))
    elif sys.argv[1] == "worker":
        worker(
            tune="--tune" in sys.argv,
            horizon="--horizon" in sys.argv,
            lens="--lens" in sys.argv,
            focus="--focus" in sys.argv,
            single="--single" in sys.argv,
        )
    else:
        if sys.argv[1] in (
            "recipe",
            "recipewide",
            "recipedraft",
            "recipehorizon",
            "recipeearly",
            "recipelens",
            "recipefocus",
            "recipelate",
            "recipeapi",
            *COMPARISONS,
            *ENCODER_TRIALS,
        ):
            ready = remote(3, setup(3) + "ss -ltnH 'sport = :29858'")
            if "192.0.2.10:29858" not in ready:
                raise SystemExit(
                    "Wait for the 5090 worker to report READY before starting recipe ranks."
                )
        with ThreadPoolExecutor(3) as pool:
            for i, item in enumerate(
                pool.map(lambda i: rank(i, sys.argv[1]), range(3))
            ):
                print(i, item)
