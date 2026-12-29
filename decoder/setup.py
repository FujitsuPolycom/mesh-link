"""Provision only the two demo checkpoints and the disposable rtx5090-host worker."""

import subprocess as sp
import hashlib
import argparse
import re
import requests
from prepare import CACHE, MODELS, ROOT, folder, pack

SNAPSHOTS = {
    "smol": ("HuggingFaceTB", "12fd25f77366fa6b3b4b768ec3050bf629380bac"),
    "qwen": ("Qwen", "c1899de289a04d12100db370d81485cdf75e47ca"),
}
SSH = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=6", "rtx5090-host"]


def remote(command):
    return sp.check_output(SSH + [command], text=True).strip()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(m):
    root = folder(m)
    root.mkdir(exist_ok=True, parents=True)
    org, revision = SNAPSHOTS[m]
    for name in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "model.safetensors",
    ]:
        path = root / name
        if path.is_file():
            continue
        url = f"https://huggingface.co/{org}/{MODELS[m][0]}/resolve/{revision}/{name}"
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            tmp = path.with_suffix(path.suffix + ".part")
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            if name == "model.safetensors" and sha(tmp) != MODELS[m][1]:
                raise ValueError("checkpoint checksum mismatch")
            tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="check existing deployment without changing files",
    )
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    marker = CACHE / "peer.txt"
    if not args.check:
        for m in MODELS:
            download(m)
            pack(m)
        sp.run(
            [
                "cargo",
                "+stable-x86_64-pc-windows-msvc",
                "build",
                "--offline",
                "--locked",
                "--release",
            ],
            cwd=ROOT,
            check=True,
        )
        sp.run(
            [
                "wsl.exe",
                "-d",
                "Ubuntu",
                "-e",
                "bash",
                "-lc",
                "export LIBRARY_PATH=/usr/lib/wsl/lib CARGO_TARGET_DIR=target-linux; ~/.cargo/bin/cargo build --offline --locked --release",
            ],
            cwd=ROOT,
            check=True,
        )
    target = marker.read_text().strip() if marker.exists() else ""
    if target and not re.fullmatch(r"/var/tmp/mesh-decode\.[a-zA-Z0-9]{10}", target):
        raise ValueError("unexpected deployment directory")
    if (
        not target
        or remote(f"test -d {target} && echo present || echo absent") == "absent"
    ):
        if args.check:
            raise RuntimeError("worker directory missing")
        if (
            remote("realpath /var/tmp") != "/var/tmp"
            or not remote("findmnt -T /var/tmp -no SOURCE").startswith(
                "/dev/mapper/pve-root"
            )
            or "nvme" not in remote("lsblk -s -n -o TRAN /dev/mapper/pve-root")
        ):
            raise RuntimeError("verify rtx5090-host local NVMe before provisioning")
        target = remote("mktemp -d /var/tmp/mesh-decode.XXXXXXXXXX")
        if not re.fullmatch(r"/var/tmp/mesh-decode\.[a-zA-Z0-9]{10}", target):
            raise RuntimeError("unexpected remote path")
        marker.write_text(target)
    files = [
        ROOT / "target-linux/release/mesh-decoder",
        ROOT / "decoder.cu",
        CACHE / "smol.first",
        CACHE / "qwen.first",
    ]
    if not args.check:
        sp.run(["scp", "-q", *files, "rtx5090-host:" + target + "/"], check=True)
        remote(
            f"cd {target} && chmod 700 mesh-decoder && /usr/local/cuda/bin/nvcc -arch=sm_120 -cubin decoder.cu -o smol.cubin && /usr/local/cuda/bin/nvcc -arch=sm_120 -DQWEN -cubin decoder.cu -o qwen.cubin"
        )
        sp.run(["scp", "-q", f"rtx5090-host:{target}/*.cubin", str(CACHE)], check=True)
    for f in files + [CACHE / "smol.cubin", CACHE / "qwen.cubin"]:
        if sha(f) != remote(f"cd {target} && sha256sum {f.name}").split()[0]:
            raise RuntimeError(f"mismatch for {f.name}")
    print("Verified rtx5090-host worker, CUDA source, GPU modules and first-stage weights.")


if __name__ == "__main__":
    main()
