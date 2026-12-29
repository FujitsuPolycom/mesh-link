"""Start, verify or stop one local-only Flare installation on rtx5090-host."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess as sp
import sys
import time

ROOT = Path(__file__).resolve().parent
DB = ROOT.parents[1] / "command-db" / "hfdb.py"
HOST = "rtx5090-host"
BASE = "/var/tmp/nvme/mesh-qwen4-cli"
BIN = BASE + "/flare/flare"
CORE = BASE + "/core/model.safetensors"
UNIT = "mesh-qwen4-5090"
PROFILE = "mesh-qwen4-mtp-rtx5090-host"
SIGNER = "937c0143f6856d3ee8ad164f62e3d804bd825d7a8750d0accb9a5849f703a8c1"
SHA = "acdc2022847909fab4dbf339e4c5c3e7beb55a8217bc391824dbd70cdf009032"
TRUST = f"/var/lib/{UNIT}/trust.toml"
REV = "0580d86d36ef07f1feb54a348e064fa1ba627677"
SSH = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=7", HOST]


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def ssh(cmd):
    return sp.check_output(SSH + [cmd], timeout=180).decode().strip()


def db(*args, raw=None):
    return (
        sp.check_output([sys.executable, str(DB), *args], input=raw, timeout=30)
        .decode()
        .strip()
    )


def configuration(approve):
    profile = json.loads((ROOT / "profile.json").read_text())
    flags = profile["serve_flags"]
    require(
        profile["profile_id"] == PROFILE
        and flags[flags.index("--trust-store") + 1] == TRUST,
        "unexpected profile",
    )
    if approve:
        profile["profile_id"] += "-first-use"
        flags += [
            "--dangerously-approve-key",
            SIGNER,
            "--dangerously-accept-publisher",
            "local-inference-lab",
        ]
    name = profile["profile_id"]
    db("upsert-profile", "--json", json.dumps(profile))
    emitted = json.loads(db("emit-flags", name, "--kind", "serve", "--json"))
    require(emitted["serve_flags"] == flags, "unexpected flags")
    return name, emitted["serve_flags"]


def hardware():
    for path, source in [
        (BASE, "/dev/md127"),
        (BASE + "/core", "/dev/md127"),
        ("/var/cache/" + UNIT, "/dev/mapper/pve-root"),
        ("/var/lib/" + UNIT, "/dev/mapper/pve-root"),
    ]:
        if path.startswith("/var/"):
            path = ssh(
                f"if [ -d {path} ]; then realpath {path}; else realpath {path.rsplit('/', 1)[0]}; fi"
            )
        require(
            ssh(f"realpath {path}") == path
            and ssh(f"findmnt -T {path} -no SOURCE") == source,
            f"check storage at {path}",
        )
    require(ssh("lsblk -sn -o TRAN /dev/md127 | grep -c nvme") != "0", "not NVMe")
    require(
        ssh("lsblk -sn -o TRAN /dev/mapper/pve-root | grep -c nvme") != "0", "not NVMe"
    )
    require(ssh("sha256sum " + BIN).split()[0] == SHA, "wrong executable")
    require(
        ssh("sha256sum " + CORE).split()[0]
        == json.loads((ROOT / "files.json").read_text())["model.safetensors"][1],
        "wrong core",
    )
    keys = json.loads(ssh(f"cat {BASE}/core/publisher.json"))
    require(
        len(keys) == 1
        and keys[0]["namespace"] == "local-inference-lab"
        and hashlib.sha256(bytes(keys[0]["public_key"])).hexdigest() == SIGNER,
        "publisher mismatch",
    )


def pid():
    return int(
        ssh(
            f"systemctl show -p MainPID --value {UNIT} 2>/dev/null || echo 0"
        ).splitlines()[0]
        or "0"
    )


def check_process(p):
    require(p > 0 and ssh(f"readlink /proc/{p}/exe") == BIN, "wrong service process")
    cmd = sp.check_output(SSH + [f"cat /proc/{p}/cmdline"])
    argv = cmd.decode().rstrip(chr(0)).split(chr(0))
    name, flags = configuration("--dangerously-approve-key" in argv)
    require(
        argv == [BIN, "run", CORE, *flags],
        "live command line differs from the saved deployment",
    )
    print(db("check-serve", name, "--stdin", raw=cmd))
    return name, flags


def start(first_use):
    hardware()
    # Inspect authenticates the metadata and checks the companion layout without running a graph.
    metadata = json.loads(
        ssh(
            f"cd {BASE} && {BIN} inspect {CORE} --json --publisher-keys {BASE}/core/publisher.json --trust-store {TRUST} --core-cache {BASE}/cache"
        )
    )
    require(
        metadata["core"]["signatures_verified"]
        and metadata["core"]["publisher"]["namespace"] == "local-inference-lab",
        "unverified metadata",
    )
    params = {x["key"]: x["value"] for x in metadata["preparation"]["parameters"]}
    require(
        params["speculation.method"] == "mtp"
        and params["speculation.draft_tokens"] == 5
        and params["speculation.has_draft"],
        "MTP missing",
    )
    (ROOT / "inspection.json").write_text(json.dumps(metadata, indent=2))
    name, flags = configuration(first_use)
    cmd = [
        "systemd-run",
        f"--unit={UNIT}",
        "--collect",
        "--service-type=exec",
        "-p",
        "DynamicUser=yes",
        "-p",
        "PrivateDevices=no",
        "-p",
        "LimitMEMLOCK=infinity",
        "-p",
        "NoNewPrivileges=yes",
        "-p",
        f"StateDirectory={UNIT}",
        "-p",
        f"CacheDirectory={UNIT}",
        "-p",
        f"Environment=HOME=/var/lib/{UNIT}",
        f"--working-directory=/var/lib/{UNIT}",
        BIN,
        "run",
        CORE,
        *flags,
    ]
    print(ssh(shlex.join(cmd)), flush=True)
    for _ in range(120):
        if not pid():
            raise RuntimeError(ssh(f"journalctl -u {UNIT} -n 15 --no-pager"))
        if ssh(
            "curl -fsS --max-time 2 http://127.0.0.1:18079/health 2>/dev/null || true"
        ):
            break
        time.sleep(1)
    else:
        raise TimeoutError("health check")
    info = check_process(pid())
    require(info == (name, flags), "command changed during launch")
    metrics = ssh(
        "curl -fsS http://127.0.0.1:18079/metrics | grep '^flare_speculative_draft_tokens '"
    )
    require(float(metrics.split()[-1]) == 5, "speculation inactive")
    print(metrics)
    build = dict(
        build_id=PROFILE + "-v077-" + REV[:8],
        cluster=HOST,
        arch="sm120-gb202",
        core_id=metadata["core"]["core_id"],
        binary_path=BIN,
        binary_sha256=SHA,
        base_sha="7af47681272586bf3d106b432e8cfc7f54444a2a",
        flags=flags,
        kv_tokens=65536,
        prefill_chunk=2048,
        max_concurrency=4,
        notes=f"Publisher-prepared GB202 TP1, Qwen4-35B-A3B, Flare 0.7.7, MTP depth five. HF revision {REV}.",
    )
    print(db("upsert-build", "--json", json.dumps(build)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "stop", "check", "first-use"])
    opts = parser.parse_args()
    p = pid()
    if p:
        check_process(p)
        if opts.action == "stop":
            ssh("systemctl stop " + UNIT)
            print("Stopped the Qwen4 service.")
        else:
            print(ssh("curl -fsS http://127.0.0.1:18079/health"))
    elif opts.action in ("start", "first-use"):
        start(opts.action == "first-use")
    elif opts.action == "check":
        raise RuntimeError("not running")
    else:
        print("Already stopped.")


if __name__ == "__main__":
    main()
