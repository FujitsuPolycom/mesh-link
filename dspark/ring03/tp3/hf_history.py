"""Local verification of deterministic history selection across prefill and decode."""

from fast_index import FastIndex
from replay import Replay
import torch


class PromptReplay(Replay):
    def __call__(self, m, *, prepublished_raw_history):
        result = super().__call__(m, prepublished_raw_history=prepublished_raw_history)
        self.checks.append(torch.cat(self.index_owner.samples[-self.sources :]))
        return result

    def finish(self, length):
        capacity = self.m.token_ids.numel()
        calls = (length + capacity - 1) // capacity
        if len(self.checks) != calls:
            raise RuntimeError("missing prefill replay checks")
        rows = torch.cat(self.checks)
        encoder_calls = sum(len(check) == 3 * capacity for check in self.checks)
        self.checks.clear()
        return dict(
            calls=calls,
            encoder_calls=encoder_calls,
            active=int((rows[:, 0] > 0).sum()),
            invalid=int((rows[:, 1] == 0).sum()),
            score_changes=int((rows[:, 2] == 0).sum()),
            tied_rows=int(rows[:, 3].sum()),
        )


def checked_capture(build, device, *, prefill=False, encoder=False):
    owner = FastIndex(device)
    with owner.install():
        obj = build()
    replay = obj if prefill else obj[2]
    # The encoder stops before the five full-rate decoder selectors.
    n = replay.m.token_ids.numel()
    expected = [n] * 3 + [128] * 5 if prefill else [n] * 8
    if encoder:
        expected = expected[:3]
    if [tuple(x.shape) for x in owner.samples] != [(rows, 4) for rows in expected] * 3:
        raise RuntimeError(
            f"incomplete selector capture: {[tuple(x.shape) for x in owner.samples]}"
        )
    replay.index_owner = owner
    if prefill:
        replay.sources = len(expected)
        replay.checks = []
    else:
        replay.selection_checks = owner.samples[-8:]
    return obj


def validate_selection(record):
    for key in ("prompt_checks", "selection_checks"):
        stats = record[key]
        if stats["active"] <= 0 or stats["invalid"] or stats["score_changes"]:
            raise RuntimeError(f"invalid history selection in {key}: {stats}")
