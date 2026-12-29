"""Exercise the offloaded drafter checks against real scored frames."""

from pathlib import Path
import json
import unittest

from hf_draft_report import audit_frames
from hf_prompt import verify
from hf_requests import validate


class TestDraftFrames(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).with_name("hf-draft")
        self.rows = json.loads((root / "r0-branch.json").read_text())
        self.frames = json.loads((root / "peer.json").read_text())

    def test_refill_and_overlap_must_be_real(self):
        audit_frames(self.rows, self.frames)
        frame = next(f for f in self.frames if f[4] == 5 and f[6] == 1 and f[7] == 1)
        for k in (6, 7):
            frame[k] ^= 1
            with self.assertRaises(AssertionError):
                audit_frames(self.rows, self.frames)
            frame[k] ^= 1

    def test_same_outputs_cannot_hide_wrong_proposal(self):
        r = next(
            r
            for r in self.rows
            if r["variant"] == "balanced" and r["topic"] == "report"
        )
        s = next(s for s in r["steps"] if isinstance(s["proposed"][0], list))
        s["proposed"][1][0] ^= 1
        with self.assertRaises(AssertionError):
            audit_frames(self.rows, self.frames)

    def test_cli_checks_what_the_worker_ran(self):
        audit_frames(self.rows, self.frames)
        baseline = next(
            r for r in self.rows if r["variant"] == "control" and r["topic"] == "prose"
        )
        r = next(
            r for r in self.rows if r["variant"] == "balanced" and r["topic"] == "prose"
        )
        start = r["frames"][0][0] - 2
        frames = self.frames[start : start + len(r["steps"]) + 1]
        for i, f in enumerate(frames, 1):
            f[0] = i
        request = dict(
            ids=r["prompt"],
            tokens=len(r["ids"]),
            seed=r["seed"],
            draft_policy="balanced",
        )
        results = [[baseline, r]] * 3
        self.assertEqual(verify(results, frames, request)["ids"], r["ids"])
        request["draft_policy"] = "ahead"
        with self.assertRaises(AssertionError):
            verify(results, frames, request)
        request["draft_policy"] = "unrecognized"
        with self.assertRaises(ValueError):
            validate(request)
        request.update(draft_policy="standard", encoder_prefill=True)
        with self.assertRaises(ValueError):
            validate(request)
