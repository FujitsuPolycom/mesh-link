"""Falsify the encoder-only comparison using the saved GPU traces."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from hf_encoder_report import compare


class TestEncoderComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).with_name("hf-encoder512") / "r0-branch.json"
        cls.rows = json.loads(path.read_text())

    def test_boundary_is_observed(self):
        for index, skipped in enumerate((0, 0, 0, 0, 1, 1, 2, 3, 0)):
            group = self.rows[5 * index : 5 * index + 5]
            result = compare(group, 512)
            self.assertEqual(result["skipped"], skipped)
            self.assertEqual(bool(result["compared_bytes"]), bool(skipped))

    def test_missing_or_changed_state_is_rejected(self):
        for bad in (
            {"bytes": 0, "differences": {}},
            {"bytes": 1024, "differences": {"feedback": 1}},
        ):
            group = deepcopy(self.rows[35:40])
            for r in group:
                r["state_check"] = bad
            with self.assertRaises(AssertionError):
                compare(group, 512)

    def test_reject_wrong_skip_or_proposal(self):
        for mistake in ("skipped", "proposal"):
            group = deepcopy(self.rows[20:25])
            r = next(r for r in group if r["encoder_enabled"])
            if mistake == "skipped":
                r["prompt_checks"]["encoder_calls"] = 0
            else:
                r["prefill"][0]["candidates"][0] ^= 1
            with self.assertRaises(AssertionError):
                compare(group, 512)
