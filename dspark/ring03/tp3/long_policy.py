"""Bounded Gumbel draws and later forks for the standalone DSpark trial."""

from concurrent.futures import ThreadPoolExecutor
from math import prod

from tail_policy import VOCAB


def block(seed, start, n, rank):
    """Jump directly to the first global PCG64 word of this block."""
    import numpy as np

    generator = np.random.PCG64(seed)
    generator.advance(start * VOCAB)
    data = generator.random_raw((n, VOCAB))
    if rank is not None:
        data = data[:, rank * 43136 : (rank + 1) * 43136]
    return (data >> 41).astype(np.float32)


class RollingNoise:
    """At most two GPU blocks plus one host read-ahead, independent of context."""

    def __init__(self, seed, device, rank=None, *, device_prefetch=False, width=8):
        if not 0 < seed < 65536 or rank not in (None, 0, 1, 2):
            raise ValueError("invalid sampling stream")
        if width not in (8, 16):
            raise ValueError("expected an 8- or 16-row sampling window")
        self.width = width
        self.seed, self.rank, self.device = seed, rank, device
        self.device_prefetch = device_prefetch
        self.stream = None
        if device_prefetch:
            import torch

            if torch.device(device).type == "cuda":
                self.stream = torch.cuda.Stream(device=device)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.start = self.end = None
        self.last = None
        self.data = self.future = None

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
        if self.future is not None and not self.future.cancelled():
            self.future.result()
        self.future = None

    def _convert(self, x):
        import torch

        words = torch.from_numpy(x).to(self.device)
        return words.add_(0.5).mul_(2**-23).log_().neg_().log_().neg_()

    def _next(self, start):
        x = block(self.seed, start, 32, self.rank)
        if not self.device_prefetch:
            return x
        if self.stream is None:
            return self._convert(x)
        import torch

        with torch.cuda.stream(self.stream):
            result = self._convert(x)
        # Complete the upload and transformation off the request thread.
        self.stream.synchronize()
        return result

    def __getitem__(self, key):
        import torch

        pos, stop = key.start, key.stop
        if key.step is not None or not 0 <= pos < stop <= pos + self.width:
            raise ValueError("draw exceeds sampling window")
        if self.last is not None and not self.last <= pos <= self.last + self.width:
            raise ValueError("unexpected position in rolling buffer")
        self.last = pos
        if self.end is None or stop > self.end:
            if self.future is None:
                self.end = pos
                fresh = self._convert(block(self.seed, pos, self.width, self.rank))
            else:
                x = self.future.result()
                if self.stream is not None:
                    x.record_stream(torch.cuda.current_stream(self.device))
                fresh = x if self.device_prefetch else self._convert(x)
            next_start = self.end + len(fresh)
            self.future = self.executor.submit(self._next, next_start)
            if self.data is not None and pos < self.end:
                # Keep overlap when only part of the prefix advances.
                fresh = torch.cat((self.data[pos - self.start :], fresh))
            elif pos > self.end:
                # Accepting the entire line plus the bonus may skip a draw.
                # The prefetched block still begins at the old exclusive end.
                fresh = fresh[pos - self.end :]
            self.data = fresh
            self.start = pos
            self.end = next_start
        return self.data[pos - self.start : stop - self.start]


def later_offer(ids, p, ordinary):
    """Score two side paths against the existing trimmed line or root fork.

    ids[10:12] are the runners-up at depths two and three on the main path.
    p[10:12] are their (conditional) scores. Prices are in verifier rows.
    """
    if len(ids) != 12 or len(p) != 12:
        raise ValueError("expected twelve IDs and twelve scores")
    for j in (1, 2):
        if (
            ids[9 + j] == ids[j]
            or not 0 <= p[9 + j] <= p[j]
            or p[j] + p[9 + j] > 1.00001
        ):
            raise ValueError("invalid runner-up")
    # A late fork repeats the anchor and common prefix. Only spend rows
    # when the prefix looks reliable and the competing token is plausible.
    if p[0] < 0.65 or 5 <= len(ordinary) <= 7:
        return ordinary
    values = {d: prod(p[: d - 1]) * p[8 + d] for d in (2, 3)}
    d = max(values, key=values.get)
    if values[d] < max(0.08, p[7]) or p[d - 1] > 0.75:
        return ordinary
    if d == 3 and len(ordinary) == 4 and values[d] <= prod(p[:4]):
        return ordinary
    return [ids[: 6 - d], [*ids[: d - 1], ids[8 + d]]]


def verify_later(paths, choices):
    """Only enter a sibling on agreement with every canonical prefix draw."""
    if (
        len(paths) != 2
        or list(map(len, paths)) not in ([5, 3], [4, 4])
        or len(choices) != 8
    ):
        raise ValueError("invalid pair layout")
    line, alt = paths
    d = len(alt) - 1
    if line[:d] != alt[:d] or line[d] == alt[d]:
        raise ValueError("invalid fork prefix")
    offset = len(line)
    if choices[:d] == alt[1:] and choices[offset : offset + d] == choices[:d]:
        return 1, offset, choices[offset:]
    count = 1
    for token in line[1:]:
        if token != choices[count - 1]:
            break
        count += 1
    return 0, 0, choices[:count]
