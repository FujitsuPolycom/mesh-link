"""Fetch the pinned SM120 TP1 payload. No publisher acceptance or execution."""

import concurrent.futures as futures
import hashlib
import json
from pathlib import Path
import time
import requests

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "core"
REV = "0580d86d36ef07f1feb54a348e064fa1ba627677"
URL = f"https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-FLARE/resolve/{REV}/"
BLOCK = 16 << 20
FILES = json.loads((ROOT / "files.json").read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(name):
    path = DEST / name
    size, digest = FILES[name]
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if path.stat().st_size != size or sha(path) != digest:
            raise RuntimeError(name)
        return
    partial = path.with_suffix(".partial")
    record = path.with_suffix(".chunks")
    seen = (
        set(record.read_text().split())
        if record.exists() and partial.exists()
        else set()
    )
    partial.touch()

    def block(i):
        end = min(size, i + BLOCK) - 1
        for attempt in range(7):
            try:
                r = requests.get(
                    URL + name, headers={"Range": f"bytes={i}-{end}"}, timeout=(15, 60)
                )
                if not (
                    (
                        r.status_code == 206
                        and r.headers.get("content-range") == f"bytes {i}-{end}/{size}"
                    )
                    or (r.status_code == 200 and i == 0 and end == size - 1)
                ):
                    raise ValueError("unexpected HTTP response " + str(r.status_code))
                if len(r.content) != end + 1 - i:
                    raise ValueError("short response")
                with partial.open("r+b") as out:
                    out.seek(i)
                    out.write(r.content)
                return i
            except Exception as e:
                print("retry", name, i, type(e).__name__, flush=True)
                if attempt == 6:
                    raise
                time.sleep(attempt + 1)

    with futures.ThreadPoolExecutor(8) as pool, record.open("a") as log:
        jobs = [
            pool.submit(block, i) for i in range(0, size, BLOCK) if str(i) not in seen
        ]
        for job in futures.as_completed(jobs):
            print(job.result(), file=log, flush=True)
    if partial.stat().st_size != size or sha(partial) != digest:
        record.write_text("")
        raise RuntimeError(f"wrong SHA-256 {name}")
    partial.replace(path)


if __name__ == "__main__":
    if (
        sha(DEST / "publisher.json")
        != "4ff839ee27c45bf97b479146e75ee226f152f65d24533a73b0b3af618c4838ad"
    ):
        raise RuntimeError("publisher profile mismatch")
    size = 0
    for name in sorted(FILES, key=lambda n: ("engram" in n, n)):
        download(name)
        size += FILES[name][0]
        print("verified", name, size, flush=True)
