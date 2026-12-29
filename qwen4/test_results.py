"""Recompute reported values from the recorded samples without CUDA or network access."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from measure import analyze, ROOT, sha


class Evidence(unittest.TestCase):
    def test_capture(self):
        r = json.loads((ROOT / "verified.json").read_text())["results"]
        self.assertEqual(
            [x["rows"] for x in r], [1, 4, 8, 16, 32, 64, 128, 512, 2048, 4096]
        )
        for row in r:
            n = row["rows"]
            self.assertEqual(row["full_bytes"], n * (20488 if n <= 32 else 32768))
            self.assertEqual(row["residual_bytes"], n * 16384)
            self.assertEqual(len(row["cases"]), 3)
            for case in row["cases"]:
                self.assertEqual(case["mismatch_bytes"], [0] * (7 if n <= 32 else 3))
                self.assertGreater(case["corrupt_projection_bytes"], 0)

    def test_raw_samples(self):
        for filename in (
            "live.json",
            "live-repeat.json",
            "network-repeat.json",
            "rebuild-check.json",
        ):
            data = json.loads((ROOT / filename).read_text())
            live = "receiver" in data
            rows = data["runs"]
            raw = "\n".join(
                f"{r['rows']} {r['trial']} {r['bytes']} {r['warmup']} {r['ns']}"
                for r in rows
            )
            with redirect_stdout(StringIO()):
                report = analyze(raw, live=live)
                with self.assertRaises(ValueError):
                    analyze(raw.split("\n", 1)[1], live=live)
            self.assertEqual(report["summary"], data["summary"])
            self.assertEqual(report["verified_including_warmups"], 6920)
            if live:
                self.assertEqual(data["receiver"]["verified"], 6920)

    def test_source_hashes(self):
        for name in ("live-repeat.json", "network-repeat.json", "rebuild-check.json"):
            for filename, digest in json.loads((ROOT / name).read_text())[
                "sha256"
            ].items():
                if Path(filename).suffix in {".rs", ".py"}:
                    path = ROOT.parent / filename
                    self.assertEqual(sha(path), digest, filename)


if __name__ == "__main__":
    unittest.main()
