"""Build and provision the Mistral demo on workstation and rtx5090-host. --check never downloads."""

import argparse
import re
import subprocess as sp
import requests
from fetch_mistral import BASE, FILES, download
from mistral_layout import (
    ROOT,
    WEIGHTS,
    CACHE,
    SSH,
    command,
    deploy,
    push,
    remote_path,
    sha,
)

METADATA = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
    "tekken.json",
)


def ensure(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify(peer):
    for path in [
        ROOT / "decoder.cu",
        ROOT / "target-linux/release/mesh-decoder",
        CACHE / "mistral.cubin",
    ]:
        ensure(
            sha(path) == command(peer, ["sha256sum", path.name]).split()[0], path.name
        )
    for file in METADATA:
        ensure((WEIGHTS / file).is_file(), file)
    for name, (length, _) in sorted(FILES.items())[5:]:
        ensure((WEIGHTS / name).stat().st_size == length, name)
    for name, (length, _) in sorted(FILES.items())[:5]:
        ensure(int(command(peer, ["stat", "-c", "%s", name])) == length, name)
    for label in ("mistral", "mistral21"):
        rows = command(peer, ["cat", f"{label}.first.map"]).splitlines()
        rows.extend((CACHE / f"{label}.last.map").read_text().splitlines())
        ensure(
            len(rows) == 363
            and sum(int(row.split()[2]) for row in rows) == 47144806400,
            "bad placement",
        )
    print("Verified executable and kernel hashes, shard sizes and placement totals.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        verify(remote_path())
        return
    CACHE.mkdir(exist_ok=True)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    marker = CACHE / "mistral-peer.txt"
    mount = sp.check_output(
        SSH + ["findmnt", "-T", "/var/tmp/models", "-no", "SOURCE,FSTYPE"], text=True
    ).strip()
    ensure(
        re.fullmatch(r"/dev/nvme[0-9]+n[0-9]+p[0-9]+ +ext4", mount),
        "verify rtx5090-host local NVMe",
    )
    if not marker.exists():
        name = sp.check_output(
            SSH + ["mktemp", "-d", "/var/tmp/models/mesh-mistral.XXXXXXXXXX"], text=True
        ).strip()
        marker.write_text(name)
    peer = remote_path()
    for meta in METADATA:
        response = requests.get(BASE + meta, timeout=90)
        response.raise_for_status()
        (WEIGHTS / meta).write_bytes(response.content)
    sp.run(
        [
            "cargo",
            "+stable-x86_64-pc-windows-msvc",
            "build",
            "--locked",
            "--release",
            "--offline",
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
    for path in [
        ROOT / "decoder.cu",
        ROOT / "target-linux/release/mesh-decoder",
        ROOT / "fetch_mistral.py",
        ROOT / "mistral-files.json",
    ]:
        push(peer, path)
    command(peer, ["chmod", "700", "mesh-decoder"])
    command(
        peer,
        [
            "/usr/local/cuda/bin/nvcc",
            "-arch=sm_120",
            "-DMISTRAL",
            "-cubin",
            "decoder.cu",
            "-o",
            "mistral.cubin",
        ],
    )
    sp.run(["scp", "-q", f"rtx5090-host:{peer}/mistral.cubin", str(CACHE)], check=True)
    with sp.Popen(
        SSH + ["cd", peer, "&&", "python3", "fetch_mistral.py", "first"]
    ) as fetch:
        for name in sorted(FILES)[5:]:
            download(WEIGHTS, name)
        ensure(fetch.wait() == 0, "remote fetch failed")
    deploy()
    verify(peer)


if __name__ == "__main__":
    main()
