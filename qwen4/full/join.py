"""Join the three verified worker packs on workstation. WSL consumes them from stdin."""

import os
import shutil
from stage_files import CACHE, RANGES


def join():
    dest = CACHE / "stage-two.bin"
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as out:
        for a, b in RANGES:
            with (CACHE / f"qwen-{a}-{b}.bin").open("rb") as src:
                shutil.copyfileobj(src, out, 16 << 20)
    os.replace(tmp, dest)
    print(dest.name, dest.stat().st_size)


if __name__ == "__main__":
    join()
