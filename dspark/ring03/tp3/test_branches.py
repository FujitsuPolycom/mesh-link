"""Ensure only a matching branch can contribute tokens or state."""

import unittest
from branches import choose_path, compact_paths, compact_select
from branches import select, split, fork_next


class ConfidenceTests(unittest.TestCase):
    def test_stable_continuation(self):
        self.assertEqual(
            choose_path([0.96] * 7 + [0.02, 0.01, 0.5], allow_short=True), 7
        )

    def test_competing_roots(self):
        self.assertEqual(
            choose_path(
                [0.39, 0.80, 0.2, 0.2, 0.2, 0.2, 0.2, 0.36, 0.24, 0.9], allow_short=True
            ),
            11,
        )

    def test_low_confidence_tail(self):
        scores = [0.95, 0.95, 0.2, 0.06, 0.05, 0.05, 0.05, 0.04, 0.01, 0.5]
        self.assertEqual(choose_path(scores, allow_short=True), 3)
        self.assertEqual(choose_path(scores, allow_short=False), 11)

    def test_bad_probability_packet(self):
        for scores in (
            [1.0] * 10,
            [0.25] * 9,
            [float("nan")] * 10,
            [0.1] * 7 + [0.4, 0.3, 0.2],
        ):
            with self.assertRaises(ValueError):
                choose_path(scores, allow_short=True)


class SharedTests(unittest.TestCase):
    def test_every_cut_and_path(self):
        paths = compact_paths(17, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        for i, base in enumerate((1, 4, 6)):
            path = paths[i]
            for length in range(1, len(path)):
                logits = [77] * 8
                indices = [0] + list(range(base, base + length))
                for k in range(length):
                    logits[indices[k]] = path[k + 1]
                self.assertEqual(
                    compact_select(paths, logits),
                    (i, indices, path[1 : 1 + length] + [77]),
                )
        self.assertEqual(compact_select(paths, [33] * 8), (0, [0], [33]))

    def test_cross_branch_poison(self):
        paths = compact_paths(17, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        self.assertEqual(
            compact_select(paths, [8, 2, 3, 4, 9, 32, 11, 92]),
            (1, [0, 4, 5], [8, 9, 32]),
        )
        self.assertEqual(
            compact_select(paths, [10, 2, 3, 4, 9, 32, 11, 92]),
            (2, [0, 6, 7], [10, 11, 92]),
        )


class BranchTests(unittest.TestCase):
    def setUp(self):
        self.paths = split(11, [2, 4, 5, 6, 8, 9, 10, 3, 8, 5, 6])

    def test_alternate_path(self):
        self.assertEqual(
            select(self.paths, [3, 99, 99, 3, 8, 19, 3, 99]), (1, 3, [3, 8, 19])
        )
        self.assertEqual(
            select(self.paths, [5, 99, 99, 5, 99, 99, 5, 2]), (2, 6, [5, 2])
        )
        self.assertEqual(
            select(self.paths, [3, 99, 99, 3, 9, 17, 3, 99]), (1, 3, [3, 9])
        )

    def test_main_and_no_match(self):
        self.assertEqual(
            select(self.paths, [2, 4, 77, 2, 8, 19, 2, 99]), (0, 0, [2, 4, 77])
        )
        self.assertEqual(select(self.paths, [9, 2, 77, 9, 8, 19, 9, 99]), (0, 0, [9]))

    def test_inconsistent_root(self):
        self.assertEqual(select(self.paths, [3, 7, 7, 6, 8, 4, 3, 1]), (0, 0, [3]))

    def test_duplicate_or_invalid(self):
        with self.assertRaises(ValueError):
            split(1, [2] * 11)
        with self.assertRaises(ValueError):
            select(self.paths, [1] * 7)

    def test_history(self):
        self.assertFalse(fork_next("adaptive", []))
        weak = dict(fork=False, emitted=[5])
        self.assertTrue(fork_next("adaptive", [weak, weak]))
        strong = dict(fork=True, paths=self.paths, winner=1, emitted=[3, 8, 4])
        self.assertFalse(fork_next("adaptive", [weak, weak, strong]))


if __name__ == "__main__":
    unittest.main()
