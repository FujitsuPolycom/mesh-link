"""Fixed shapes for the private early-layer readout, with no target decisions on the wire."""

import struct

LAYERS = (12, 20, 28, 36, 39, 40)
FOCUS = (12, 20, 28, 32, 34, 36, 38, 40)
SINGLE = (38, 40)
HEADER = struct.Struct("<6I")
SIZE = struct.Struct("<I")
ROWS, HIDDEN, VOCAB = 8, 5120, 129280


def offsets(lengths):
    lengths = tuple(n for n in lengths if n)
    if not (
        (len(lengths) == 1 and 1 <= lengths[0] <= 8)
        or lengths in ((3, 3, 2), (5, 3), (6, 2))
    ):
        raise ValueError("invalid baseline path lengths")
    return [i for length in lengths for i in range(length)]


def read(conn, n):
    data = bytearray(n)
    view = memoryview(data)
    while view:
        count = conn.recv_into(view)
        if not count:
            raise EOFError("short layer read")
        view = view[count:]
    return data
