"""Rebuild the diagnostic in the private directory created by ../prepare.ps1.
Use --fetch only when the pinned model is missing. No shared Python installs.
"""

import argparse
import hashlib
import subprocess as sp
from pathlib import Path
from stage_files import ROOT, CACHE, SSH, PEER, PY, RANGES, save
from join import join


def remote(cmd):
    return sp.check_output(SSH + [f"cd {PEER} && {cmd}"], text=True).strip()


def check_files(files, remote_subdir):
    dest = PEER + "/" + remote_subdir
    sp.run(["scp", "-q", *files, f"rtx5090-host:{dest}/"], check=True)
    for f in files:
        if (
            hashlib.sha256(f.read_bytes()).hexdigest()
            != remote(f"sha256sum {remote_subdir}/{f.name}").split()[0]
        ):
            raise RuntimeError(f"source mismatch {f.name}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--deps", action="store_true")
    p.add_argument("--repack", action="store_true")
    a = p.parse_args()
    if remote("realpath .") != PEER or not remote(
        "findmnt -T . -no SOURCE,FSTYPE"
    ).startswith("/dev/nvme"):
        raise RuntimeError("check rtx5090-host NVMe directory")
    remote("mkdir -p full")
    check_files(
        [
            ROOT / name
            for name in (
                "source.py",
                "pack.py",
                "engine.py",
                "worker.py",
                "experts.py",
                "expert.cu",
            )
        ],
        "full",
    )
    if a.deps:
        if remote("test -d deps && echo yes || echo no") == "yes":
            raise RuntimeError("deps already exists")
        remote(
            f"{PY} -m pip install --target deps --no-cache-dir --disable-pip-version-check --no-deps transformers==5.23.0 huggingface-hub==1.33.0 tokenizers==0.23.2 regex httpx httpcore h11 anyio tqdm pyyaml typer hf-xet"
        )
    if a.fetch:
        check_files(
            [
                ROOT.parent / "fetch_model.py",
                ROOT.parent / "files.json",
                ROOT.parent.parent / "decoder/fetch_mistral.py",
                ROOT.parent.parent / "decoder/mistral-files.json",
            ],
            ".",
        )
        sp.run(
            SSH + [f"cd {PEER} && python3 -Bu fetch_model.py 8 1 2 3 4 5 6 7 9"],
            check=True,
        )
    remote(
        "cd full && /usr/local/cuda/bin/nvcc -arch=sm_120 -cubin expert.cu -o expert.cubin"
    )
    for path in [
        "full/expert.cubin",
        "model/config.json",
        "model/tokenizer-compat/tokenizer.json",
        "model/tokenizer-compat/chat_template.jinja",
    ]:
        dest = CACHE / Path(path).name
        sp.run(["scp", "-q", f"rtx5090-host:{PEER}/{path}", dest], check=True)
        if (
            hashlib.sha256(dest.read_bytes()).hexdigest()
            != remote(f"sha256sum {path}").split()[0]
        ):
            raise RuntimeError(f"bad copy of {path}")
    if a.repack or not (CACHE / "stage-two.bin").exists():
        for lo, hi in RANGES:
            save(lo, hi)
        join()
    print("Ready for generate.py")


if __name__ == "__main__":
    main()
