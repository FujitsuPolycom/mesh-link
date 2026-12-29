"""Compare replay to the saved control and repeat a prompt after other histories."""

import json
import sys
from pathlib import Path
from generate import REMOTE, single

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    path = Path(sys.argv[1])
    if path.exists():
        raise FileExistsError(path)
    REMOTE[REMOTE.index("full/worker.py")] = "full/speed/entry.py"
    prev = json.loads((ROOT / "validation.json").read_text())
    order = [0, 1, 2, 3, 0, 2]
    result = single([prev["tasks"][i] for i in order])
    path.write_text(json.dumps(result, indent=2))
    for i, new in zip(order, result["results"], strict=True):
        orig = prev["reference"]["results"][i]
        print(
            i,
            len(new["ids"]),
            new["ids"] == orig["ids"],
            orig["logits_sha256"] == new["logits_sha256"],
            round(new["tps"], 2),
        )
        if new["ids"] != orig["ids"] or orig["logits_sha256"] != new["logits_sha256"]:
            raise ValueError(i)
