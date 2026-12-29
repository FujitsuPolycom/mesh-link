"""Greedy tree semantics without device or model dependencies."""


def split(anchor, ids):
    if len(ids) != 11 or len({ids[0], ids[7], ids[9]}) < 3:
        raise ValueError("three different root candidates are required")
    return [[anchor, *ids[:2]], [anchor, *ids[7:9]], [anchor, ids[9]]]


def select(paths, choices):
    if (
        len(choices) != 8
        or list(map(len, paths)) != [3, 3, 2]
        or len({p[0] for p in paths}) != 1
    ):
        raise ValueError("bad branch layout")
    # The first copy is canonical. No branch may change its root decision.
    root = choices[0]
    for i, start in enumerate((0, 3, 6)):
        p = paths[i]
        if p[1] != root or choices[start] != root:
            continue
        count = 1
        for target, guess in zip(
            choices[start : start + len(p) - 1], p[1:], strict=True
        ):
            if target != guess:
                break
            count += 1
        return i, start, choices[start : start + count]
    return 0, 0, [root]


def fork_next(policy, steps):
    if policy == "linear":
        return False
    if policy == "fork":
        return True
    if policy != "adaptive":
        raise ValueError(policy)
    # Probe a long continuation after using the entire short path.
    if len(steps) < 2:
        return False
    if steps[-1]["fork"] and len(steps[-1]["emitted"]) == len(
        steps[-1]["paths"][steps[-1]["winner"]]
    ):
        return False
    return sum(len(x["emitted"]) <= 2 for x in steps[-3:]) >= 2


def choose_path(chances, *, allow_short):
    """Score only paths that fit a prepared verifier shape.

    Ten probabilities arrive from the draft model. Seven are conditional on
    its greedy path, then two alternative root probabilities and the probable
    second token on the runner-up path. These are proxies for acceptance.
    """
    if len(chances) != 10 or not all(0 <= v <= 1 for v in chances):
        raise ValueError("invalid draft probabilities")
    p, q, r, s = chances[0], *chances[7:]
    if q > p or r > q or p + q + r > 1.00001:
        raise ValueError("inconsistent top three")
    value = prob = 1.0
    for i, v in enumerate(chances[:7]):
        prob *= v
        value += prob
        if i == 2:
            short = value
    # Prior TP3 median step times in milliseconds, frozen before the trials.
    scores = {
        7: value / 83.59,
        11: (1 + p * (1 + chances[1]) + q * (1 + s) + r) / 77.21,
    }
    if allow_short:
        scores[3] = short / 69.51
    return max(scores, key=scores.get)


def compact_paths(anchor, ids):
    if len(ids) != 11 or len({ids[0], ids[7], ids[9]}) != 3:
        raise ValueError("expected three distinct roots")
    return [[anchor, *ids[:3]], [anchor, *ids[7:9]], [anchor, *ids[9:11]]]


def compact_select(paths, choices):
    if (
        len(choices) != 8
        or list(map(len, paths)) != [4, 3, 3]
        or len({p[0] for p in paths}) != 1
    ):
        raise ValueError("invalid compact tree")
    # One choice per unique node. Only descend when the target asks for a child.
    take = [0]
    for j, offset in enumerate((1, 4, 6)):
        if choices[0] != paths[j][1]:
            continue
        for k, token in enumerate(paths[j][1:]):
            if choices[take[-1]] != token:
                break
            take.append(offset + k)
        return j, take, [choices[t] for t in take]
    return 0, take, [choices[0]]
