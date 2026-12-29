"""Position-coupled sampling and an experimental eight-row draft allocator."""

VOCAB = 129280
LIMIT = 256


def noise_table(seed, device, rank=None):
    """One Gumbel per absolute prediction position and global vocabulary ID.

    Identical PCG64 words on x86 and ARM, independent of TP shard, tree shape,
    or previous accept counts. Only for bounded diagnostic requests.
    """
    import numpy as np
    import torch

    if not 0 < seed < 65536:
        raise ValueError("invalid request seed")
    # Take the high 23 bits. The half-bin offset keeps both endpoints open.
    data = np.random.PCG64(seed).random_raw((LIMIT, VOCAB))
    if rank is not None:
        data = data[:, rank * 43136 : (rank + 1) * 43136]
    words = torch.from_numpy((data >> 41).astype(np.float32)).to(device)
    return words.add_(0.5).mul_(2**-23).log_().neg_().log_().neg_()


def allocate(candidates, chances, mode, choice, cutoff=0.10):
    """Leave existing three-way decisions unchanged. Reuse only cut line tails."""
    if choice == 11 or mode == "confidence":
        return candidates[:choice]
    if choice != 7 or mode not in ("trim", "reinvest"):
        raise ValueError("unknown verification policy")
    survival = 1.0
    keep = 1
    for depth, prob in enumerate(chances[:7], 1):
        survival *= prob
        if survival < cutoff:
            break
        keep = depth
    if mode == "reinvest" and keep <= 5:
        # Pay for a second anchor and at least one alternate. Fill spare
        # positions on the main path when both alternate tokens already fit.
        main = max(4, keep)
        return [candidates[:main], candidates[7 : 7 + 6 - main]]
    return candidates[:keep]


def balanced_offer(candidates, chances, ordinary):
    """Use two roots only when the predicted extra yield covers the second path."""
    reach = 1.0
    line = pair = 1.0
    for i, score in enumerate(chances[:7]):
        reach *= score
        line += reach
        if i < 4:
            pair += reach
    alt = chances[7] * (1 + chances[9])
    pair += alt
    fork = 1 + chances[0] * (1 + chances[1]) + alt + chances[8]
    if pair > 1.06 * max(line, fork):
        return [candidates[:4], candidates[7:9]]
    return ordinary


def choose_pair(paths, choices):
    if len(paths) != 2 or [len(p) for p in paths] not in ([5, 3], [6, 2]):
        raise ValueError("bad pair")
    if len(choices) != 8 or paths[0][0] != paths[1][0] or paths[0][1] == paths[1][1]:
        raise ValueError("bad roots")
    offset = len(paths[0])
    alt = choices[0] == paths[1][1] and choices[offset] == choices[0]
    start = offset if alt else 0
    count = 1
    for token in paths[int(alt)][1:]:
        if choices[start + count - 1] != token:
            break
        count += 1
    return int(alt), start, choices[start : start + count]
