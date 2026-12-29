"""Proposal layouts and the wire format for the private TP3 draft comparison."""

import struct
from itertools import accumulate
from operator import mul

from branches import choose_path, split
from tail_policy import allocate, balanced_offer, VOCAB

ARMS = ("base", "overlap", "wide8", "wide12", "wide16", "adaptive", "guarded")
HEADER = struct.Struct("<7i")
REPLY = struct.Struct("<20i")


def layout(arm, anchor, values):
    """Choose a verifier shape from the current proposal without target scores."""
    size = 7 if arm in ("base", "overlap", "guarded") else 15
    if len(values) != 2 * size + 6:
        raise ValueError("invalid Markov result length")
    ids = [int(t) for t in values[: size + 3]]
    p = values[size + 3 :]
    if any(not 0 <= t < VOCAB for t in ids) or any(not 0 <= s <= 1 for s in p):
        raise ValueError("invalid proposal")
    main = ids[:size]
    roots = ids[size:]
    small_ids = main[:7] + roots + [0]
    scores = p[:7] + p[size:]
    if size == 7:
        offer = allocate(
            small_ids, scores, "trim", choose_path(scores, allow_short=False)
        )
        offer = balanced_offer(small_ids, scores, offer)
        if len(offer) == 11:
            return 8, split(anchor, offer)
        if isinstance(offer[0], list):
            return 8, [[anchor, *path] for path in offer]
        return 8, [[anchor, *offer]]

    # Charge each extra path for a second copy of the pending token.
    # Root scores after Gumbel perturbation are proxies for survival.
    reach = list(accumulate(p[:size], mul))
    alt = p[size] * (1 + p[size + 2])
    candidates = []
    for rows in (8, 12, 16):
        if arm != "adaptive" and arm != f"wide{rows}":
            continue
        for fork in (False, True):
            depth = rows - 1 - (3 if fork else 0)
            extra = alt if fork else 0.0
            estimate = 1 + sum(reach[:depth]) + extra
            cost = {8: 1.0, 12: 1.09, 16: 1.18}[rows] + 0.045 * fork
            candidates.append((estimate / cost, rows, depth, fork))
    _, rows, depth, fork = max(candidates)
    paths = [[anchor, *main[:depth]]]
    if fork:
        paths.append([anchor, *roots[:2]])
    return rows, paths


def pack(seq, rows, paths):
    ids = [t for p in paths for t in p[1:]]
    lengths = [len(p) for p in paths] + [0] * (3 - len(paths))
    return REPLY.pack(seq, rows, *lengths, *ids, *([0] * (15 - len(ids))))


def unpack(words, seq, anchor):
    actual, rows, *body = words
    lengths, ids = body[:3], body[3:]
    lengths = [n for n in lengths if n]
    if (
        actual != seq
        or rows not in (8, 12, 16)
        or not lengths
        or any(n < 2 for n in lengths)
        or sum(lengths) > rows
        or (len(lengths) > 1 and sum(lengths) != rows)
        or any(not 0 <= t < VOCAB for t in ids)
    ):
        raise ValueError("bad horizon response")
    paths = []
    for length in lengths:
        paths.append([anchor, *ids[: length - 1]])
        ids = ids[length - 1 :]
    if len({p[1] for p in paths}) != len(paths):
        raise ValueError("duplicate root")
    return rows, paths


def select(paths, choices, budget):
    """Only the canonical anchor draw selects a sibling, even on a root tie."""
    winner = offset = 0
    start = 0
    for i, path in enumerate(paths):
        if i and path[1] == paths[0][1]:
            # A fork on guess two must match both target draws on the
            # duplicated prefix before using the sibling's continuation.
            if (
                len(path) == 3
                and choices[:2] == path[1:3]
                and choices[start : start + 2] == choices[:2]
            ):
                winner, offset = i, start
                break
            start += len(path)
            continue
        if choices[0] == path[1] and choices[start] == choices[0]:
            winner, offset = i, start
            if i:
                break
        start += len(path)
    take = 1
    for token in paths[winner][1:]:
        if take >= budget or choices[offset + take - 1] != token:
            break
        take += 1
    return winner, offset, choices[offset : offset + take]


def boundaries(paths):
    """Share only the pending-token prefix common to all siblings."""
    for winner, path in enumerate(paths):
        for n in range(2 if winner else 1, len(path) + 1):
            yield (winner, n), path[:n]
