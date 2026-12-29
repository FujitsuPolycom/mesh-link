"""Check the recorded warm, single-stream MTP measurements offline."""

import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent


class Evidence(unittest.TestCase):
    def test_long_and_wake(self):
        rows = json.loads((ROOT / "long.json").read_text())
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({r["tag"] for r in rows}), 3)
        for r in rows:
            self.assertEqual(r["computed"], 61440)
            self.assertEqual(r["cached"], 0)
            self.assertEqual(r["generated"], 128)
            self.assertGreater(r["accepted"], 0)
            self.assertEqual(r["offered"], r["timings"]["draft_n"])
            self.assertAlmostEqual(r["prefill_tps"], 61440 / r["prefill_s"])
            self.assertAlmostEqual(r["decode_tps"], 127 / r["decode_s"])
        wake = json.loads((ROOT / "wake.json").read_text())
        self.assertTrue(wake["sleep"]["is_sleeping"])
        self.assertGreater(wake["timings"]["draft_n_accepted"], 0)
        self.assertIn("Mars", wake["content"])

    def test_publisher_and_drafts(self):
        data = json.loads((ROOT / "inspection.json").read_text())
        self.assertTrue(data["core"]["signatures_verified"])
        self.assertEqual(data["core"]["publisher"]["namespace"], "local-inference-lab")
        p = {x["key"]: x["value"] for x in data["preparation"]["parameters"]}
        self.assertEqual(p["speculation.method"], "mtp")
        self.assertEqual(p["speculation.draft_tokens"], 5)
        self.assertTrue(p["speculation.has_draft"])

    def test_measurements(self):
        rows = json.loads((ROOT / "benchmark.json").read_text())
        self.assertEqual(len(rows), 21)
        cases = [512, 2048, 8192, 16384, 32768, "coding", "story"]
        self.assertEqual(
            {(r["case"], r["trial"]) for r in rows},
            {(c, i) for c in cases for i in (1, 2, 3)},
        )
        self.assertEqual(len({r["tag"] for r in rows}), len(rows))
        for r in rows:
            self.assertEqual(r["cached"], 0)
            self.assertEqual(r["computed"], r["prompt_tokens"])
            if isinstance(r["case"], int):
                self.assertEqual(r["case"], r["computed"])
            self.assertEqual(r["generated"], 128 if isinstance(r["case"], int) else 512)
            self.assertGreater(r["accepted"], 0)
            self.assertGreaterEqual(r["offered"], r["accepted"])
            self.assertEqual(r["offered"], r["timings"]["draft_n"])
            self.assertEqual(r["accepted"], r["timings"]["draft_n_accepted"])
            self.assertAlmostEqual(r["computed"] / r["prefill_s"], r["prefill_tps"])
            self.assertAlmostEqual(
                (r["generated"] - 1) / r["decode_s"], r["decode_tps"]
            )
            self.assertAlmostEqual(
                r["timings"]["predicted_per_second"], r["decode_tps"], places=3
            )


if __name__ == "__main__":
    unittest.main()
