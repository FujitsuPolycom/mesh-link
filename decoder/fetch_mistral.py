"""Download disjoint parts of the published BF16 checkpoint on the two hosts."""

import concurrent.futures as futures
from pathlib import Path
import hashlib
import json
import sys
import time
import requests

ROOT = Path(__file__).resolve().parent
BASE = "https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501/resolve/8f4e4ef338fcc155464a42e15580e27a3bc91dd9/"
FILES = json.loads((ROOT / "mistral-files.json").read_text())
LOCAL = ROOT.parent / "models" / "Mistral-Small-24B-Instruct-2501"
BLOCK = 16 << 20


def download(folder, name):
    size, expected = FILES[name]
    dest = folder / name
    partial = dest.with_suffix(".partial")
    done = dest.with_suffix(".chunks")
    if not dest.exists():
        seen = (
            set(done.read_text().split())
            if partial.exists() and done.exists()
            else set()
        )

        def block(i):
            if str(i) in seen:
                return
            end = min(i + BLOCK, size) - 1
            for n in range(7):
                try:
                    r = requests.get(
                        BASE + name,
                        headers={"Range": f"bytes={i}-{end}"},
                        timeout=(15, 60),
                    )
                    if (
                        r.status_code != 206
                        or r.headers.get("content-range") != f"bytes {i}-{end}/{size}"
                        or len(r.content) != end + 1 - i
                    ):
                        raise RuntimeError(
                            (i, r.status_code, r.headers.get("content-range"))
                        )
                    with partial.open("r+b") as out:
                        out.seek(i)
                        out.write(r.content)
                    return
                except Exception as e:
                    print("retry", i, n, type(e).__name__, str(e)[:80], flush=True)
                    if n == 6:
                        raise
                    time.sleep(n + 1)

        partial.touch()
        with futures.ThreadPoolExecutor(6) as pool, done.open("a") as log:
            for i, _ in zip(
                range(0, size, BLOCK), pool.map(block, range(0, size, BLOCK))
            ):
                if str(i) not in seen:
                    print(i, file=log, flush=True)
                if i % (512 << 20) == 0:
                    print(name, i // (1 << 20), "MiB", flush=True)
    path = dest if dest.exists() else partial
    with path.open("rb") as f:
        if (
            path.stat().st_size != size
            or hashlib.file_digest(f, "sha256").hexdigest() != expected
        ):
            raise ValueError(f"hash mismatch for {name}")
    if path != dest:
        partial.replace(dest)
    print("verified", name, flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage not in ("first", "last"):
        raise ValueError(stage)
    folder = ROOT if stage == "first" else LOCAL
    folder.mkdir(exist_ok=True, parents=True)
    names = sorted(FILES)
    for name in names[:5] if stage == "first" else names[5:]:
        download(folder, name)
