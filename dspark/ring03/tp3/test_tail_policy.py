import unittest
from itertools import product
from unittest.mock import patch

from tail_policy import allocate, choose_pair


class SamplingTests(unittest.TestCase):
    def test_noise_matches_global_shards_and_softmax(self):
        import torch
        from tail_policy import noise_table

        with patch("tail_policy.LIMIT", 4):
            bank = noise_table(987, "cpu")
            parts = [noise_table(987, "cpu", rank) for rank in range(3)]
            self.assertTrue(torch.equal(torch.cat(parts, dim=1), bank))
            self.assertFalse(torch.equal(noise_table(988, "cpu"), bank))
            self.assertTrue(torch.isfinite(bank).all())
            p = torch.tensor([0.1, 0.2, 0.3, 0.4])
            draws = (p.log() + bank.reshape(-1, 4)).argmax(dim=1)
            freq = torch.bincount(draws) / len(draws)
            torch.testing.assert_close(freq, p, atol=0.005, rtol=0)
            with self.assertRaises(ValueError):
                noise_table(0, "cpu")


class TailTests(unittest.TestCase):
    def test_selective_pair_replaces_weak_line_or_fork(self):
        from tail_policy import balanced_offer

        ids = list(range(11))
        for base in (ids, ids[:4]):
            self.assertEqual(
                balanced_offer(
                    ids, [0.66, 0.93, 0.9, 0.9, 0.03, 0.02, 0.01, 0.25, 0.04, 0.8], base
                ),
                [ids[:4], ids[7:9]],
            )
            self.assertEqual(
                balanced_offer(ids, [0.99] * 7 + [0.005, 0.001, 0.9], base), base
            )

    def test_saved_alternate_and_reject_bad_commit(self):
        from pathlib import Path
        import json
        from tail_report import audit_record

        path = Path(__file__).with_name("tail-test") / "r0-branch.json"
        records = json.loads(path.read_text())
        r, step = next(
            (r, s)
            for r in records
            for s in r["steps"]
            if r["temperature"] == 1 and len(s["paths"]) == 2 and s["winner"] == 1
        )
        self.assertTrue(audit_record(r))
        step["winner"] = 0
        with self.assertRaises(AssertionError):
            audit_record(r)

    def test_budget_and_prefixes(self):
        ids = list(range(11))
        for keep in range(1, 8):
            p = [1.0] * keep + [0.09] * (7 - keep) + [0.0, 0.0, 1.0]
            self.assertEqual(allocate(ids, p, "trim", 7), ids[:keep])
            self.assertEqual(allocate(ids, p, "reinvest", 11), ids)
            self.assertEqual(allocate(ids, p, "confidence", 7), ids[:7])
            offered = allocate(ids, p, "reinvest", 7)
            if keep <= 5:
                a, b = offered
                self.assertEqual(len(a) + len(b) + 2, 8)
                self.assertEqual(a, ids[: max(keep, 4)])
                self.assertEqual(b, ids[7 : 7 + len(b)])
            else:
                self.assertEqual(offered, ids[:keep])

    def test_cumulative_and_minimum(self):
        self.assertEqual(allocate(list(range(11)), [0.5] * 7, "trim", 7), [0, 1, 2])
        self.assertEqual(allocate(list(range(11)), [0.0] * 7, "trim", 7), [0])

    def test_pair_never_emits_an_unverified_token(self):
        for size in (5, 6):
            paths = [list(range(size)), [0, *range(9, 16 - size)]]
            for match in product([False, True], repeat=6):
                for root in (1, 9, 42):
                    answers = []
                    flags = iter(match)
                    for p in paths:
                        answers.extend(
                            [token if next(flags) else 42 for token in p[1:]]
                        )
                        answers.append(99)
                    answers[0] = root
                    winner, start, taken = choose_pair(paths, answers)
                    self.assertEqual(taken[0], root)
                    self.assertEqual(taken[:-1], paths[winner][1 : len(taken)])
                    self.assertEqual(taken, answers[start : start + len(taken)])
                    self.assertEqual(winner, int(root == answers[size] == 9))
                    if len(taken) < len(paths[winner]):
                        self.assertNotEqual(paths[winner][len(taken)], taken[-1])

    def test_duplicate_root_disagreement(self):
        paths = [[0, 1, 2, 3, 4], [0, 5, 6]]
        self.assertEqual(choose_pair(paths, [5, 2, 3, 4, 9, 1, 6, 7]), (0, 0, [5]))
        with self.assertRaises(ValueError):
            choose_pair([paths[0], [0, 1, 7]], [1] * 8)
