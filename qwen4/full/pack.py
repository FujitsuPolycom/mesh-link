"""Serialize stage-two tensors verbatim to a Windows-native NVMe file over SSH."""

import sys
import hashlib
import json
import struct
import torch
from source import Reader


def dump(name, part):
    fields = []
    for k, t in part.items():
        if not t.is_contiguous():
            raise ValueError(k)
        fields.append([k, str(t.dtype).split(".")[-1], list(t.shape), t.nbytes])
    header = json.dumps([name, fields]).encode()
    out = sys.stdout.buffer
    out.write(struct.pack("<I", len(header)))
    out.write(header)
    digest = hashlib.sha256()
    for k, t in part.items():
        a = memoryview(t.view(torch.uint8).numpy().reshape(-1))
        digest.update(a)
        out.write(a)
    out.write(digest.digest())
    out.flush()
    print(name, digest.hexdigest(), file=sys.stderr, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(6)
    r = Reader("model")
    for n in range(int(sys.argv[1]), int(sys.argv[2])):
        dump(n, r.part(n))
    if int(sys.argv[2]) == 40:
        dump("tail", r.tail())
