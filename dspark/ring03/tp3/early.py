"""Choose which of the first two uncertain guesses gets a second continuation."""

from itertools import accumulate
from operator import mul

from horizon import layout


def cases():
    from draft_cases import prompts

    return [
        *prompts(),
        (
            "repair",
            "Write a grounded short story about two siblings restoring an abandoned radio tower. "
            "Use vivid descriptions of the repair and keep the dialogue natural.\n\n"
            "The box that supposedly held the last ceramic insulators contained only",
            384,
        ),
    ]


def propose(arm, anchor, ids, scores):
    _, paths = layout("base", anchor, ids[:10] + scores[:10])
    if arm == "base" or len(ids) == 11:
        return paths
    if (
        arm != "second"
        or len(ids) != 12
        or len(scores) != 12
        or not 0 <= scores[10] <= scores[1]
        or ids[10] == ids[1]
    ):
        raise ValueError("invalid second-position proposal")
    p, q, third, next_q = scores[0], scores[7], scores[8], scores[9]
    prefix = list(accumulate(scores[:7], mul))
    backup = p * scores[10]
    # Compare the expected additional tokens against the exact layout being
    # displaced. All three plans use the existing eight-row graphs.
    old = sum(prefix[: len(paths[0]) - 1])
    if len(paths) > 1:
        old += q * (1 + next_q)
    if len(paths) == 3:
        old += third
    split = sum(prefix[:2]) + backup + q
    pair = sum(prefix[:4]) + backup
    if max(split, pair) <= old + 0.015:
        return paths
    alt = [anchor, ids[0], ids[10]]
    if split > pair:
        return [[anchor, *ids[:2]], alt, [anchor, ids[7]]]
    return [[anchor, *ids[:4]], alt]
