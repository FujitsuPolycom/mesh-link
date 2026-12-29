import math
import unittest

from lens_report import boundary, hypotheses
from lens_wire import offsets


class ReadoutTests(unittest.TestCase):
    def test_repeated_draws(self):
        self.assertEqual(offsets([3, 3, 2]), [0, 1, 2, 0, 1, 2, 0, 1])
        self.assertEqual(offsets([5, 3, 0]), [0, 1, 2, 3, 4, 0, 1, 2])
        self.assertEqual(offsets([1, 0, 0]), [0])
        for bad in ([4, 3, 1], [8, 1], [9, 0], []):
            with self.assertRaises(ValueError):
                offsets(bad)

    def test_exact_decision_includes_bonus(self):
        paths = [[9, 10, 11], [9, 15, 16], [9, 17]]
        self.assertEqual(boundary(paths, [19, 0, 0, 19, 0, 0, 19, 1]), (0, 1, 19))
        self.assertEqual(boundary(paths, [15, 0, 0, 15, 16, 2, 15, 1]), (1, 3, 2))
        self.assertEqual(boundary(paths, [15, 0, 0, 10, 16, 2, 15, 1]), (0, 1, 15))
        self.assertEqual(boundary(paths, [17, 0, 0, 17, 16, 2, 17, 1]), (2, 2, 1))

    def test_rank_conditional_bonuses(self):
        paths = [[1, 5, 6], [1, 10]]
        top = [[5, 10, 3], [6, 7], [8, 9], [5, 10, 3], [11, 12]]
        probabilities = [
            [0.6, 0.3, 0.1],
            [0.6, 0.4],
            [0.9, 0.1],
            [0.6, 0.3, 0.1],
            [0.9, 0.1],
        ]
        keys = hypotheses(
            paths, top, [[math.log(x) for x in row] for row in probabilities]
        )
        self.assertEqual(keys[:4], [(0, 3, 8), (1, 2, 11), (0, 2, 7), (0, 1, 3)])
        self.assertEqual(len(keys), len(set(keys)))
        self.assertNotIn((0, 1, 5), keys)
        self.assertNotIn((0, 2, 6), keys)
        self.assertNotIn((0, 1, 10), keys)
