import unittest
from itertools import product

from long_policy import RollingNoise, later_offer, verify_later


class NoiseTests(unittest.TestCase):
    def test_read_ahead_preserves_draws_on_reset_and_full_accept(self):
        import torch

        for seed in (93, 103):
            a = RollingNoise(seed, "cpu", 0)
            b = RollingNoise(seed, "cpu", 0, device_prefetch=True)
            try:
                for start in (501, 502, 510, 518, 526, 534, 542, 543, 549, 557, 565):
                    self.assertTrue(
                        torch.equal(a[start : start + 7], b[start : start + 7])
                    )
            finally:
                a.close()
                b.close()

    def test_seven_proposals_may_advance_eight_positions(self):
        import torch
        from unittest.mock import patch
        from tail_policy import noise_table

        # Seven proposal draws plus a target bonus land one beyond the
        # loaded range when the seventh draw ends exactly at a block edge.
        with patch("tail_policy.LIMIT", 64):
            ref = noise_table(4702, "cpu")
        stream = RollingNoise(4702, "cpu")
        try:
            for pos in (0, 1, 9, 17, 25, 33, 41, 49, 57):
                self.assertTrue(torch.equal(stream[pos : pos + 7], ref[pos : pos + 7]))
        finally:
            stream.close()

    def test_shards_match_random_access_at_overlaps_and_page_edges(self):
        import numpy as np
        import torch
        from unittest.mock import patch
        from tail_policy import noise_table

        # Compare against the original full table on an overlapping segment,
        # with jumps spanning the first two noise blocks and a page edge.
        with patch("tail_policy.LIMIT", 80):
            ref = noise_table(511, "cpu")
        for rank in [None, 0, 1, 2]:
            view = ref if rank is None else ref[:, rank * 43136 : (rank + 1) * 43136]
            stream = RollingNoise(511, "cpu", rank)
            try:
                for pos in (12, 13, 15, 23, 30, 38, 41, 49, 50, 52, 54, 59, 67, 71):
                    for n in (3, 4, 8):
                        self.assertTrue(
                            torch.equal(stream[pos : pos + n], view[pos : pos + n])
                        )
                self.assertLessEqual(len(stream.data), 39)
                with self.assertRaises(ValueError):
                    stream[0:4]
            finally:
                stream.close()
        # Equivalent independent word indexing at a position outside the
        # old table and across a logical page boundary, with no earlier calls.
        stream = RollingNoise(511, "cpu")
        try:
            g = np.random.PCG64(511)
            g.advance(1023 * 129280)
            raw = g.random_raw((5, 129280))
            u = torch.from_numpy((raw >> 41).astype(np.float32))
            expected = -torch.log(-torch.log((u + 0.5) * 2**-23))
            self.assertTrue(torch.equal(stream[1023:1028], expected))
        finally:
            stream.close()


class LaterTests(unittest.TestCase):
    def test_detect_wrong_live_branch_and_hidden_token_change(self):
        import json
        from pathlib import Path
        from long_report import audit_record, offer

        path = Path(__file__).with_name("long-test") / "r0-branch.json"
        rows = json.loads(path.read_text())
        for d in (2, 3):
            r, step = next(
                (r, s)
                for r in rows
                if r["seed"] and r["rep"] >= 0
                for s in r["steps"]
                if len(s["paths"]) == 2
                and len(s["paths"][1]) == d + 1
                and s["winner"] == 1
            )
            self.assertTrue(audit_record(r, offer_rule=offer))
            offset = len(step["paths"][0])
            step["choices"][offset + d - 1] ^= 1
            with self.assertRaises(AssertionError):
                audit_record(r, offer_rule=offer)
            step["choices"][offset + d - 1] ^= 1
        stress = next(r for r in rows if len(r["ids"]) == 1024)
        self.assertTrue(audit_record(stress, offer_rule=offer))
        stress["ids"][900] ^= 1
        with self.assertRaises(AssertionError):
            audit_record(stress, offer_rule=offer)

    def test_stop_count_uses_complete_round_cost(self):
        from long_report import through_stop

        r = {
            "ids": [10, 11, 12, 13, 1, 14, 15, 16],
            "steps": [
                {"committed": 3, "seconds": 0.25},
                {"committed": 2, "seconds": 0.5},
                {"committed": 2, "seconds": 0.1},
            ],
        }
        self.assertEqual(through_stop(r), (4, 0.75))
        r["ids"][0] = 1
        self.assertEqual(through_stop(r), (0, 0))
        r["ids"] = [10] * 8
        self.assertEqual(through_stop(r), (7, 0.85))

    def test_always_check_the_primary_draw_at_each_prefix(self):
        # Even if the sibling draws its own alternative after a matching
        # prefix, the primary draw at the fork remains authoritative.
        paths = [[9, 4, 6, 8], [9, 4, 6, 7]]
        self.assertEqual(
            verify_later(paths, [4, 6, 8, 11, 4, 6, 7, 23]), (0, 0, [4, 6, 8, 11])
        )
        self.assertEqual(
            verify_later(paths, [4, 6, 7, 11, 4, 6, 7, 23]), (1, 4, [4, 6, 7, 23])
        )
        self.assertEqual(
            verify_later(paths, [4, 6, 7, 11, 4, 5, 7, 23]), (0, 0, [4, 6, 7])
        )

    def test_late_decision(self):
        ids = list(range(12))
        p = [0.99, 0.44, 0.8, 0.5, 0.4, 0.3, 0.1, 0.005, 0.002, 0.5, 0.4, 0.04]
        self.assertEqual(later_offer(ids, p, ids[:4]), [[0, 1, 2, 3], [0, 10]])
        self.assertEqual(later_offer(ids, p, ids[:7]), ids[:7])
        p[1:3] = [0.93, 0.4]
        p[10:] = [0.02, 0.32]
        self.assertEqual(later_offer(ids, p, ids[:4]), [[0, 1, 2], [0, 1, 11]])
        p[11] = 0.001
        self.assertEqual(later_offer(ids, p, ids[:4]), ids[:4])
        p[11] = 0.9
        with self.assertRaises(ValueError):
            later_offer(ids, p, ids[:4])

    def test_duplicate_disagreement_cannot_change_primary(self):
        for d in (2, 3):
            main = list(range(7 - d))
            side = [*main[:d], 42]
            off = len(main)
            answers = [*side[1:], *([88] * (off - d)), *side[1:], 101]
            self.assertEqual(
                verify_later([main, side], answers), (1, off, [*side[1:], 101])
            )
            for i in range(d):
                wrong = answers.copy()
                wrong[off + i] = 72
                self.assertEqual(verify_later([main, side], wrong), (0, 0, side[1:]))

    def test_exhaust_matching_prefixes(self):
        for d in (2, 3):
            main = list(range(7 - d))
            side = [*main[:d], 42]
            for draws in product((1, 2, 3, 4, 42, 77), repeat=len(main) - 1):
                full = [*draws, 99, *draws[:d], 55]
                winner, start, out = verify_later([main, side], full)
                self.assertEqual(out, full[start : start + len(out)])
                self.assertEqual(out[:-1], [main, side][winner][1 : len(out)])
                self.assertEqual(winner, int(list(draws[:d]) == side[1:]))
                if not winner and len(out) < len(main):
                    self.assertNotEqual(main[len(out)], out[-1])
