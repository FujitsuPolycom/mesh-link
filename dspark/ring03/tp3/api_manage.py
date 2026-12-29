"""Start or drain the private API using the existing isolated NVMe deployment."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor

from checkout_lab import HOSTS, remote, setup
from hf_lab import rank, worker


def state(i):
    pid_file = "draft.pid" if i == 3 else "native.pid"
    expected = "server.py .*--resident" if i == 3 else f"verify.py {i} recipeapi"
    return remote(
        i,
        setup(i)
        + f"""
if test -f {pid_file} && test "$(readlink /proc/$(cat {pid_file})/cwd || true)" = "$PWD"; then
    if tr '\\0' ' ' < /proc/$(cat {pid_file})/cmdline | grep -q -- '{expected} '; then
        echo api
    else
        echo other
    fi
else
    echo off
fi""",
    )


def statuses():
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(state, range(4)))


def stop():
    current = statuses()
    if current == ["off"] * 4:
        return
    if current[0] != "api":
        raise RuntimeError(f"No API coordinator. Current processes {current}")
    remote(0, setup(0) + "touch stop-api")
    for _ in range(60):
        if statuses() == ["off"] * 4:
            print("The three target ranks and the 5090 drafter exited.")
            return
        time.sleep(1)
    raise TimeoutError("The processes did not drain in time.")


def start():
    current = statuses()
    if current == ["api"] * 4:
        print("The lab is already running.")
        return
    if current != ["off"] * 4:
        raise RuntimeError(f"An earlier lab job is still running {current}")
    for i in range(3):
        remote(
            i,
            setup(i)
            + 'test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"',
        )
    remote(0, setup(0) + "rm -f stop-api")
    print("Loading the drafter on rtx5090-host.", flush=True)
    worker(resident=True, tune=True)
    for _ in range(300):
        if "192.0.2.10:29858" in remote(3, setup(3) + "ss -ltnH 'sport = :29858'"):
            break
        if state(3) != "api":
            raise RuntimeError(remote(3, setup(3) + "tail -10 draft-api.log"))
        time.sleep(2)
    else:
        raise TimeoutError("Waiting for the RTX 5090 worker")
    print("Loading three GB10 ranks.", flush=True)
    with ThreadPoolExecutor(3) as pool:
        print(list(pool.map(lambda i: rank(i, "recipeapi"), range(3))), flush=True)
    for _ in range(300):
        if remote(0, setup(0) + "ss -ltnH 'sport = :8033'"):
            return
        if remote(0, setup(0) + "if test -f native.exit; then echo exit; fi"):
            raise RuntimeError(remote(0, setup(0) + "tail -12 native.log"))
        time.sleep(2)
    raise TimeoutError("Waiting for the API listener")


if __name__ == "__main__":
    if sys.argv[1:] == ["stop"]:
        stop()
    elif sys.argv[1:] == ["start"]:
        start()
    else:
        print(dict(zip(HOSTS, statuses(), strict=True)))
