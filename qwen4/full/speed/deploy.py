"""Deploy only the replay code to the existing private checkpoint directory."""

from pathlib import Path
import hashlib
import subprocess as sp
from stage_files import ROOT, PEER, SSH, CACHE


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    local = Path(__file__).resolve().parent
    files = [
        local / n for n in ("replay.py", "entry.py", "session.py", "profile_decode.py")
    ]
    relative = [
        "full/" + s
        for s in ("source.py", "engine.py", "worker.py", "experts.py", "expert.cubin")
    ]
    code = {k: ROOT / Path(k).name for k in relative}
    code["full/expert.cubin"] = CACHE / "expert.cubin"
    code.update({"full/speed/" + p.name: p for p in files})
    origin = sp.check_output(
        SSH + [f"cd {PEER} && realpath . && findmnt -T . -no SOURCE"], text=True
    ).splitlines()
    if origin[0] != PEER or not origin[1].startswith("/dev/nvme"):
        raise RuntimeError("check rtx5090-host storage first")
    sp.run(SSH + [f"cd {PEER} && mkdir -p full/speed"], check=True)
    sp.run(["scp", "-q", *files, "rtx5090-host:" + PEER + "/full/speed/"], check=True)
    actual = sp.check_output(
        SSH + [f"cd {PEER} && sha256sum " + " ".join(code)], text=True
    )
    digests = {line.split()[1]: line.split()[0] for line in actual.splitlines()}
    if digests != {k: sha(v) for k, v in code.items()}:
        raise RuntimeError("peer and local builds disagree")
    print("Verified both worker implementations, expert binary and replay code.")


if __name__ == "__main__":
    main()
