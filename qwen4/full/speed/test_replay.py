"""Audit cold starts, matched controls, wire hashes and opposite prompt histories."""

from pathlib import Path
import hashlib
import json
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read(name):
    return json.loads((HERE / name).read_text())


class ReplayEvidence(unittest.TestCase):
    def test_paired(self):
        base = read("../validation.json")
        for placement in ("single", "split"):
            eager = read(f"eager-{placement}.json")
            replay = read(f"replay-{placement}.json")
            self.assertEqual(eager["order"], [0, 1, 2, 3, 3, 2, 0, 2, 3])
            self.assertEqual(eager["order"], replay["order"])
            self.assertEqual(eager["sha256"], replay["sha256"])
            for p, h in replay["sha256"].items():
                if p.endswith(".py") or p.endswith(".cu"):
                    self.assertEqual(
                        hashlib.sha256((ROOT / p).read_bytes()).hexdigest(), h
                    )
            for d in (eager, replay):
                test = d["first"]["results"]
                tail = d["last"]["results"] if d["last"] else test
                for i, x, y in zip(d["order"], test, tail, strict=True):
                    expected = base["reference"]["results"][i]
                    self.assertEqual(x["ids"], expected["ids"])
                    self.assertEqual(x["ids"], y["ids"])
                    self.assertEqual(y["logits_sha256"], expected["logits_sha256"])
                    self.assertEqual(len(x["elapsed_ns"]), len(x["ids"]))
                    self.assertEqual(x["elapsed_ns"], sorted(set(x["elapsed_ns"])))
                    self.assertAlmostEqual(
                        x["tps"],
                        1e9
                        * (len(x["ids"]) - 1)
                        / (x["elapsed_ns"][-1] - x["elapsed_ns"][0]),
                    )
                    if placement == "split":
                        self.assertEqual(len(x["boundary_sha256"]), 64)
                        self.assertEqual(x["boundary_sha256"], y["boundary_sha256"])
                        self.assertEqual(
                            x["activation_bytes"],
                            (len(base["tasks"][i][0]) + len(x["ids"]) - 1) * 16384,
                        )
            for x, y in zip(
                eager["first"]["results"], replay["first"]["results"], strict=True
            ):
                self.assertEqual(x["boundary_sha256"], y["boundary_sha256"])

    def test_session(self):
        d = read("session-verified.json")
        rows = d["requests"]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["input_ids"], rows[-1]["input_ids"])
        self.assertEqual(
            rows[0]["last"]["logits_sha256"], rows[-1]["last"]["logits_sha256"]
        )
        self.assertEqual(len(rows[1]["input_ids"]) + rows[1]["limit"], 512)
        self.assertEqual(len(rows[1]["last"]["ids"]), rows[1]["limit"])
        for request, ref in zip(rows, d["reference"]["results"], strict=True):
            self.assertEqual(request["first"]["ids"], ref["ids"])
            self.assertEqual(request["last"]["logits_sha256"], ref["logits_sha256"])
            self.assertEqual(
                request["first"]["boundary_sha256"], request["last"]["boundary_sha256"]
            )

    def test_profile(self):
        d = read("profile.json")
        self.assertEqual(len(d["per_module"]), 12)
        for row in d["per_module"]:
            for label, count in [
                ("recurrent", 30),
                ("indexed_attention", 10),
                ("experts_and_router", 40),
                ("mixer", 80),
            ]:
                self.assertEqual(sum(x[0] == label for x in row), count)


if __name__ == "__main__":
    unittest.main()
