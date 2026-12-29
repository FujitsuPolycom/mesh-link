"""CPU checks against the original Tekken vocabulary and the published chat template."""

import base64
import json
import unittest
import tiktoken
from jinja2.sandbox import ImmutableSandboxedEnvironment
from generate import tokenize
from mistral_layout import WEIGHTS, D, F, V, Q, KV

PROMPTS = [
    "What is the capital of France? Answer in one sentence.",
    "What is 1234 + 5678? Give only the number.",
    "Write a short story about a small robot that discovers a library under the sea.",
    "In two sentences, explain how two GPUs can run one language model over Ethernet.",
    "The quick brown fox, l'été, café, こんにちは! 0123456789",
]


class TestMistral(unittest.TestCase):
    def test_template(self):
        reference = json.loads((WEIGHTS / "tekken.json").read_text(encoding="utf8"))
        cfg = reference["config"]
        n_special = cfg["default_num_special_tokens"]
        regular = {
            base64.b64decode(t["token_bytes"]): t["rank"]
            for t in reference["vocab"]
            if t["rank"] < V - n_special
        }
        encoder = tiktoken.Encoding(
            "tekken-ref",
            pat_str=cfg["pattern"],
            mergeable_ranks=regular,
            special_tokens={},
        )
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["strftime_now"] = lambda _: "2026-12-18"
        # Transformers uses generation tags to track assistant spans.
        # This single-turn fixture contains no assistant history.
        source = (WEIGHTS / "chat_template.jinja").read_text(encoding="utf8")
        template = env.from_string(
            source.replace("{%- generation -%}", "{%- if true -%}").replace(
                "{%- endgeneration -%}", "{%- endif -%}"
            )
        )
        for prompt in PROMPTS:
            with self.subTest(prompt=prompt):
                system = "You are a helpful assistant."
                markup = template.render(
                    messages=[
                        dict(role="system", content=system),
                        dict(role="user", content=prompt),
                    ],
                    bos_token="<s>",
                    eos_token="</s>",
                    add_generation_prompt=True,
                )
                self.assertEqual(
                    markup,
                    f"<s>[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT][INST]{prompt}[/INST]",
                )

                def encode(text):
                    return [x + n_special for x in encoder.encode_ordinary(text)]

                expected = [1, 17, *encode(system), 18, 3, *encode(prompt), 4]
                self.assertEqual(tokenize("mistral", prompt)[1], expected)

    def test_total(self):
        per_layer = 2 * (2 * D + D * (2 * Q + 2 * KV + 3 * F))
        idx = json.loads((WEIGHTS / "model.safetensors.index.json").read_text())
        self.assertEqual(
            2 * (D + 2 * D * V) + 40 * per_layer, idx["metadata"]["total_size"]
        )
        self.assertGreater(idx["metadata"]["total_size"], 32 << 30)
        self.assertLess(21 * per_layer + 2 * D * V, 32 << 30)


if __name__ == "__main__":
    unittest.main()
