"""Build ordered maps into original BF16 shards. Only layer 20 straddles shards five and six."""

import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess as sp
import sys

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT.parent / "models" / "Mistral-Small-24B-Instruct-2501"
CACHE = ROOT / "cache"
SHARDS = json.loads((ROOT / "mistral-files.json").read_text())
SSH = ["ssh", "-T", "-oBatchMode=yes", "rtx5090-host"]
D, Q, KV, F, V = 5120, 4096, 1024, 32768, 131072
LAYER = {
    "input_layernorm": [D],
    "self_attn.q_proj": [Q, D],
    "self_attn.k_proj": [KV, D],
    "self_attn.v_proj": [KV, D],
    "self_attn.o_proj": [D, Q],
    "post_attention_layernorm": [D],
    "mlp.gate_proj": [F, D],
    "mlp.up_proj": [F, D],
    "mlp.down_proj": [D, F],
}


def read_header(path):
    with path.open("rb") as f:
        start = int.from_bytes(f.read(8), "little")
        if not 0 < start < 2**20:
            raise ValueError("bad header")
        header = json.loads(f.read(start))
    header.pop("__metadata__", None)
    return start + 8, header


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def boundary(root, number):
    # Preserve tensor bytes and offsets within the small cross-host fragment.
    path = root / f"model-{number:05d}-of-00010.safetensors"
    base, header = read_header(path)
    out = root / f"boundary-{number}.safetensors"
    fragment = {}
    offsets = []
    total = 0
    for key, value in header.items():
        if key.startswith("model.layers.20."):
            a, b = value["data_offsets"]
            offsets.append((base + a, b - a))
            fragment[key] = {**value, "data_offsets": [total, total + b - a]}
            total += b - a
    if not offsets:
        raise ValueError("empty boundary")
    h = json.dumps(fragment, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with path.open("rb") as src, out.open("wb") as dest:
        dest.write(struct.pack("<Q", len(h)) + h)
        for a, size in offsets:
            src.seek(a)
            while size:
                chunk = src.read(min(size, 16 << 20))
                if not chunk:
                    raise EOFError("missing boundary data")
                dest.write(chunk)
                size -= len(chunk)
    return out


def layout(root, side, cut, dest):
    first = side == "first"
    keys = {}
    if first:
        keys["model.embed_tokens.weight"] = [V, D]
    for i in range(cut) if first else range(cut, 40):
        for k, shape in LAYER.items():
            keys[f"model.layers.{i}.{k}.weight"] = shape
    if not first:
        keys.update({"model.norm.weight": [D], "lm_head.weight": [V, D]})
    files = sorted(SHARDS)[:5] if first else sorted(SHARDS)[5:]
    if first and cut == 21:
        files.append("boundary-6.safetensors")
    if not first and cut == 20:
        files.append("boundary-5.safetensors")
    entries = {}
    for fname in files:
        p = root / fname
        size = p.stat().st_size
        if fname in SHARDS and size != SHARDS[fname][0]:
            raise ValueError(fname)
        base, header = read_header(p)
        for key, x in header.items():
            if key not in keys:
                continue
            a, b = x["data_offsets"]
            expected = 2
            for axis in keys[key]:
                expected *= axis
            if (
                key in entries
                or x["dtype"] != "BF16"
                or x["shape"] != keys[key]
                or b - a != expected
                or a < 0
                or base + b > size
            ):
                raise ValueError(key)
            entries[key] = f"{fname} {base + a} {expected}\n"
    if entries.keys() != keys.keys():
        raise ValueError(f"missing {keys.keys() - entries.keys()}")
    name = "mistral" if cut == 20 else "mistral21"
    out = dest / f"{name}.{side}.map"
    out.write_bytes("".join(entries[k] for k in keys).encode("ascii"))
    return sha(out)


def remote_path():
    peer = (CACHE / "mistral-peer.txt").read_text().strip()
    if not re.fullmatch(r"/var/tmp/models/mesh-mistral\.[a-zA-Z0-9]{10}", peer):
        raise ValueError("invalid deployment directory")
    return peer


def command(peer, cmd):
    return sp.check_output(SSH + ["cd", peer, "&&", *cmd], text=True).strip()


def push(peer, path):
    sp.run(["scp", "-q", path, "rtx5090-host:" + peer + "/"], check=True)
    if command(peer, ["sha256sum", path.name]).split()[0] != sha(path):
        raise RuntimeError("remote hash mismatch")


def deploy():
    peer = remote_path()
    push(peer, Path(__file__).resolve())
    push(peer, ROOT / "mistral-files.json")
    push(peer, boundary(WEIGHTS, 6))
    expected = command(peer, ["python3", "mistral_layout.py", "first"]).splitlines()
    cross = WEIGHTS / "boundary-5.safetensors"
    sp.run(["scp", "-q", f"rtx5090-host:{peer}/{cross.name}", cross], check=True)
    if sha(cross) != expected[0]:
        raise RuntimeError("boundary copy mismatch")
    results = {}
    for cut in (20, 21):
        results[str(cut)] = {
            "first": expected[cut - 19],
            "last": layout(WEIGHTS, "last", cut, CACHE),
        }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["first"]:
        print(sha(boundary(ROOT, 5)))
        for split in (20, 21):
            print(layout(ROOT, "first", split, ROOT))
    elif len(sys.argv) == 1:
        deploy()
    else:
        raise SystemExit("unexpected arguments")
