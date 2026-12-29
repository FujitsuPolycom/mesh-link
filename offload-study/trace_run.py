"""Profile only our synthetic prompts on a private port. Restore the ordinary worker in finally."""

import json
import shlex
import subprocess as sp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "native-flare"))
import serve as srv  # noqa: E402


def cmd(*args):
    return srv.ssh(shlex.join(args))


def main():
    srv.hardware()
    srv.check_process(srv.pid())
    unit = srv.UNIT
    tag = "mtp-trace-" + str(int(time.time()))
    obj = json.loads((srv.ROOT / "profile.json").read_text())
    obj["profile_id"] = "rtx5090-host-mtp-nsys-private"
    flags = obj["serve_flags"]
    flags[flags.index("--port") + 1] = "18082"
    obj["notes"] = (
        "Isolated Nsight measurement on loopback. Same signed binary and core as mesh-qwen4-mtp-rtx5090-host."
    )
    srv.db("upsert-profile", "--json", json.dumps(obj))
    profile = json.loads(
        srv.db("emit-flags", obj["profile_id"], "--kind", "serve", "--json")
    )
    assert profile["serve_flags"] == flags and "--verify-weights" in flags
    state = "/var/lib/" + unit
    name = state + "/" + tag
    options = [
        "systemd-run",
        "--unit=" + tag,
        "--collect",
        "--service-type=exec",
        "-p",
        "DynamicUser=yes",
        "-p",
        "User=" + unit,
        "-p",
        "PrivateDevices=no",
        "-p",
        "LimitMEMLOCK=infinity",
        "-p",
        "NoNewPrivileges=yes",
        "-p",
        "StateDirectory=" + unit,
        "-p",
        "CacheDirectory=" + unit,
        "-p",
        "Environment=HOME=" + state,
        "-p",
        "RuntimeMaxSec=200",
        "--working-directory=" + state,
        "/usr/local/bin/nsys",
        "profile",
        "--trace=cuda",
        "--cuda-graph-trace=node",
        "--sample=none",
        "--cpuctxsw=none",
        "--output=" + name,
        "--export=sqlite",
        "--delay=15",
        srv.BIN,
        "run",
        srv.CORE,
        *flags,
    ]
    print("trace file", name, flush=True)
    verify = """curl -fsS http://127.0.0.1:18079/metrics |grep -e ^flare_requests_admitted_total -e ^flare_requests_completed_total -e ^flare_requests_cancelled_total"""
    values = dict(v.split() for v in srv.ssh(verify).splitlines())
    if int(values["flare_requests_admitted_total"]) != int(
        values["flare_requests_completed_total"]
    ) + int(values["flare_requests_cancelled_total"]):
        raise RuntimeError("server busy")
    before = srv.pid()
    ctrl = {}
    try:
        cmd("systemctl", "stop", unit)
        cmd(*options)
        ready = False
        for _ in range(100):
            if srv.ssh(f"systemctl is-active {tag} || true") != "active":
                raise RuntimeError(srv.ssh(f"journalctl -u {tag} -n 14 --no-pager"))
            if srv.ssh(
                "curl -fsS -m 1 http://127.0.0.1:18082/health 2>/dev/null || true"
            ):
                ready = True
                break
            time.sleep(1)
        if not ready:
            raise TimeoutError("trace startup timeout")
        pid = int(
            srv.ssh(
                "pgrep -x flare | while read p; do if grep -qs '^0::/system.slice/"
                + tag
                + ".service' /proc/$p/cgroup; then echo $p;fi;done"
            )
        )
        assert pid != before and srv.ssh(f"readlink /proc/{pid}/exe") == srv.BIN
        argv = sp.check_output(srv.SSH + [f"cat /proc/{pid}/cmdline"])
        assert argv.decode().rstrip(chr(0)).split(chr(0)) == [
            srv.BIN,
            "run",
            srv.CORE,
            *flags,
        ]
        print(srv.db("check-serve", obj["profile_id"], "--stdin", raw=argv), flush=True)
        for case, prompt in [
            (
                "code",
                "Write a complete Python implementation of a linked list with insert, remove and iteration and tests.",
            ),
            (
                "story",
                "Write a detailed fantasy adventure novel about cathedral bells under the sea. Start with chapter one.",
            ),
        ]:
            data = dict(
                model="qwen4-35b-a3b",
                messages=[dict(role="user", content=prompt)],
                max_tokens=160,
                temperature=0.0,
                reasoning_effort="off",
            )
            c = sp.check_output(
                srv.SSH
                + [
                    "curl -fsS -m 60 -H Content-Type:application/json --data-binary @- http://127.0.0.1:18082/v1/chat/completions"
                ],
                input=json.dumps(data).encode(),
            )
            ctrl[case] = json.loads(c)["timings"]
            print(case, ctrl[case], flush=True)
            time.sleep(0.4)
        ctrl["metrics"] = srv.ssh(
            "curl -fsS http://127.0.0.1:18082/metrics |grep ^flare_speculative_"
        ).splitlines()
        ctrl["trace"] = name
        (ROOT / f"{tag}.json").write_text(json.dumps(ctrl, indent=2))
        cmd("kill", "-TERM", str(pid))
        for _ in range(60):
            if srv.ssh(f"systemctl is-active {tag} || true") != "active":
                break
            time.sleep(1)
        print(srv.ssh(f"journalctl -u {tag} -n 12 --no-pager |cut -c1-230"), flush=True)
    finally:
        srv.ssh(f"if systemctl is-active --quiet {tag}; then systemctl stop {tag}; fi")
        if not srv.pid():
            srv.start(False)
        else:
            srv.check_process(srv.pid())


if __name__ == "__main__":
    main()
