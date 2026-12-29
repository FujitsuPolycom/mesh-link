"""Reject missing history checks and mismatched prompt or timing pairs."""

import json
from pathlib import Path
import unittest

from hf_chunks import pair_summary
from hf_report import selection_checks
from hf_prompt import verify


class PrefillTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).with_name("hf-512") / "r0-branch.json"
        self.rows = json.loads(path.read_text())

    def test_one_live_tail_position(self):
        group = self.rows[6:12]
        case = pair_summary(group, 512)
        self.assertEqual(case["prompt"], 513)
        self.assertEqual(case[512]["prefill_steps"], 2)
        self.assertEqual(case[512]["transfer_rows"], 128)
        r = group[1]
        selection_checks(r)
        self.assertEqual(r["prompt_checks"]["active"], 3 * 512 + 5 * 129)
        r["prompt_checks"]["active"] -= 5
        with self.assertRaises(AssertionError):
            selection_checks(r)

    def test_cross_capacity_change_is_distinct_from_drafter_error(self):
        group = self.rows[12:18]
        self.assertEqual(pair_summary(group, 512)["first_difference"], 0)
        group[3]["ids"][0] ^= 1
        with self.assertRaises(AssertionError):
            pair_summary(group, 512)

    def test_counterbalance_order_matters(self):
        group = self.rows[6:12]
        group[-2:] = group[-2:][::-1]
        with self.assertRaises(AssertionError):
            pair_summary(group, 512)

    def test_reject_replayed_result_at_wrong_capacity(self):
        root = Path(__file__).with_name("hf-1024")
        # Select the 1,024-row control and first remote member for the
        # boundary prompt, with exactly its corresponding journal segment.
        ranks = []
        for i in range(3):
            case = json.loads((root / f"r{i}-branch.json").read_text())[6:12]
            ranks.append([r for r in case if r["capacity"] == 1024 and r["rep"] == 0])
        r = ranks[0][0]
        request = dict(
            ids=r["prompt"], tokens=len(r["ids"]), seed=r["seed"], prefill_rows=1024
        )
        frames = json.loads((root / "peer.json").read_text())
        start = next(j for j, s in enumerate(frames) if s[4] == 7 and s[1] == 897)
        segment = frames[start : start + 1 + len(ranks[0][1]["steps"])]
        for j, s in enumerate(segment, 1):
            s[0] = j
        self.assertEqual(verify(ranks, segment, request)["ids"], r["ids"])
        request["prefill_rows"] = 512
        with self.assertRaises(AssertionError):
            verify(ranks, segment, request)
