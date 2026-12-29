"""Audit saved runs independently of torch, CUDA, and the LAN."""

import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent


class TestValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((ROOT / "validation.json").read_text(encoding="utf8"))

    def test_outputs_and_wire(self):
        d = self.data
        prompts = d["tasks"]
        control = d["reference"]["results"]
        self.assertEqual(len(control), len(prompts))
        self.assertEqual(len(prompts), 4)
        self.assertEqual(d["reference"]["layers"], [0, 40])
        self.assertEqual(d["first"]["layers"], [0, 20])
        self.assertEqual(d["last"]["layers"], [20, 40])
        seen = set()
        for row, a, b in zip(
            d["comparison"], d["first"]["results"], d["last"]["results"], strict=True
        ):
            i, mode = row["prompt"], row["mode"]
            self.assertNotIn((i, mode), seen)
            seen.add((i, mode))
            self.assertEqual(a["ids"], control[i]["ids"])
            self.assertEqual(a["ids"], b["ids"])
            self.assertEqual(b["logits_sha256"], control[i]["logits_sha256"])
            self.assertEqual(a["boundary_sha256"], b["boundary_sha256"])
            self.assertEqual(len(a["boundary_sha256"]), 64)
            self.assertEqual(len(b["logits_sha256"]), 64)
            self.assertTrue(a["ids"])
            self.assertEqual(
                row["payload"],
                (len(prompts[i][0]) + len(a["ids"]) - 1)
                * {"residual": 16384, "full": 20488}[mode],
            )
            self.assertEqual(row["payload"], a["activation_bytes"])
            self.assertEqual(row["payload"], b["activation_bytes"])
            self.assertTrue(row["tokens_ok"] and row["logits_ok"] and row["wire_ok"])
            if i in (0, 1):
                self.assertEqual(row["text"].strip(), ("Paris", "6912")[i])
        self.assertEqual(seen, {(i, m) for i in range(4) for m in ("residual", "full")})

    def test_sources(self):
        for f in (
            "engine.py",
            "worker.py",
            "experts.py",
            "expert.cu",
            "source.py",
            "generate.py",
            "verify.py",
        ):
            self.assertEqual(
                hashlib.sha256((ROOT / f).read_bytes()).hexdigest(),
                self.data["sha256"][f],
            )


if __name__ == "__main__":
    unittest.main()
