"""Verify width selection independently of the CUDA workers."""

import unittest
from policy import Depth


class DepthTests(unittest.TestCase):
    def test_drops_after_two_early_rejections_and_recovers(self):
        p = Depth("adaptive")
        widths = []
        for count in (0, 2, 1, 3, 3, 5, 7):
            width = p.choose()
            widths.append(width)
            p.observe(width, count)
        self.assertEqual(widths, [7, 7, 3, 3, 3, 7, 7])

    def test_new_request_has_no_history(self):
        p = Depth("adaptive")
        p.observe(7, 1)
        p.observe(7, 0)
        self.assertEqual(p.choose(), 3)
        self.assertEqual(Depth("adaptive").choose(), 7)

    def test_history_and_fixed_modes(self):
        for mode, w in (("full", 7), ("short", 3)):
            p = Depth(mode)
            for count in (w, 0, w, 0, 1, 0, 0):
                self.assertEqual(p.choose(), w)
                p.observe(w, count)
        for args in [(7, 8), (7, -1), (3, 3)]:
            with self.assertRaises(ValueError):
                Depth("full").observe(*args)


if __name__ == "__main__":
    unittest.main()
