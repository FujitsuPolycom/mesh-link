from copy import deepcopy
import json
from pathlib import Path
import unittest

from hf_prompt import verify, verify_all
from hf_requests import needs_history, validate


class OffloadTest(unittest.TestCase):
    def test_one_supported_capacity_per_launch(self):
        sample = dict(ids=[17] * 740, tokens=128, seed=8)
        self.assertTrue(needs_history([dict(sample, prefill_rows=512)]))
        self.assertTrue(needs_history([dict(sample, prefill_rows=1024)]))
        for bad in (512.0, 0, 257, 4096):
            with self.assertRaises(ValueError):
                validate(dict(sample, prefill_rows=bad))
        with self.assertRaises(ValueError):
            needs_history([sample, dict(sample, prefill_rows=512)])

    def test_input_boundaries(self):
        validate(dict(ids=[0, 129279], tokens=494, seed=65535))
        validate(dict(ids=[1] * 1903, tokens=128, seed=1))
        small = dict(ids=[1], tokens=495, seed=1)
        large = dict(ids=[1], tokens=496, seed=1)
        self.assertFalse(needs_history([small]))
        self.assertTrue(needs_history([small, large]))
        with self.assertRaises(ValueError):
            needs_history([large, dict(ids=[1], tokens=2031, seed=1)])
        for ids, tokens, seed in [
            ([], 2, 1),
            ([1], 1, 1),
            ([1], 2031, 1),
            ([1], 2.5, 1),
            ([1], 64, True),
            ([1], 2, 0),
            ([1], 2, 65536),
            ([-1], 2, 1),
            ([129280], 2, 1),
        ]:
            with self.assertRaises(ValueError):
                validate(dict(ids=ids, tokens=tokens, seed=seed))

    def test_reject_wrong_prefix_or_reply(self):
        root = Path(__file__).with_name("hf-recipe")
        ranks = [
            json.loads((root / f"r{i}-branch.json").read_text())[6:8] for i in range(3)
        ]
        r = ranks[0][0]
        request = dict(ids=r["prompt"], tokens=len(r["ids"]), seed=r["seed"])
        frames = [
            f
            for f in json.loads((root / "peer.json").read_text())
            if 289 <= f[1] and f[0] >= 52 and f[0] < 81
        ]
        for i, frame in enumerate(frames, 1):
            frame[0] = i
        self.assertEqual(verify(ranks, frames, request)["ids"], r["ids"])
        frames[0][1] -= 1
        with self.assertRaises(AssertionError):
            verify(ranks, frames, request)
        frames[0][1] += 1
        broken = deepcopy(ranks)
        for _, draft in broken:
            draft["ids"][11] ^= 1
        with self.assertRaises(AssertionError):
            verify(broken, frames, request)

    def test_long_replay_requires_selection_coverage_and_one_contiguous_journal(self):
        root = Path(__file__).with_name("hf-wide")
        ranks = [json.loads((root / f"r{i}-branch.json").read_text()) for i in range(3)]
        requests = [
            dict(ids=r["prompt"], tokens=len(r["ids"]), seed=r["seed"])
            for r in ranks[0][::2]
        ]
        frames = json.loads((root / "peer.json").read_text())
        drafts = verify_all(ranks, frames, requests)
        self.assertEqual([len(r["ids"]) for r in drafts], [32, 384, 1024, 128, 32])
        self.assertEqual(
            [r["prefill"][0]["offset"] for r in drafts], [385, 289, 612, 1775, 0]
        )
        with self.assertRaises(AssertionError):
            verify_all(ranks, frames[:-1], requests)
        stats = ranks[2][5]["prompt_checks"]
        stats["active"] -= 1
        with self.assertRaises(AssertionError):
            verify_all(ranks, frames, requests)
        stats["active"] += 1
        ranks[1][1]["selection_checks"]["score_changes"] = 1
        with self.assertRaises(AssertionError):
            verify_all(ranks, frames, requests)
