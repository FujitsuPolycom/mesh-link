"""Check that paired timing evidence cannot silently accept different work."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from fast_report import replay, work


class TimingChecks(unittest.TestCase):
    def test_arms_are_paired_in_opposite_orders(self):
        cases = list(work())
        self.assertEqual(len(cases), 20)
        for seed in (4702, 4802, 7138):
            group = [(arm, method) for _, s, _, _, arm, method in cases if s == seed]
            self.assertEqual(group[-1], ("target", "fast"))
            self.assertEqual([a for a, _ in group[:2]], [group[0][0]] * 2)
            self.assertEqual([a for a, _ in group[2:4]], [group[2][0]] * 2)
            self.assertEqual({group[0][0], group[2][0]}, {"trim", "later"})
            self.assertEqual(
                [m for _, m in group[:2]], [m for _, m in group[2:4]][::-1]
            )
            self.assertEqual({m for _, m in group[:2]}, {"dense", "fast"})

    def test_reject_failed_cross_check_and_missing_tail(self):
        evidence = Path(__file__).with_name("fast-proof")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for file in evidence.iterdir():
                if file.name.startswith("r"):
                    (root / file.name).write_bytes(file.read_bytes())
            self.assertEqual([r["blocks"] for r in replay(root)], [221] * 3)
            last = root / "r2-index-probe.json"
            rows = json.loads(last.read_text())
            rows[-1]["counts"][2] = 1
            last.write_text(json.dumps(rows))
            with self.assertRaises(AssertionError):
                replay(root)
            last.write_text(json.dumps(rows[:-1]))
            with self.assertRaises(AssertionError):
                replay(root)
