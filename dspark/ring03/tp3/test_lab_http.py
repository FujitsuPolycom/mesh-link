import unittest

from hf_requests import API_CONTEXT
from lab_http import TextBuffer, RequestError, validate, render


class ApiTests(unittest.TestCase):
    def test_combined_limit(self):
        self.assertEqual(validate({}, API_CONTEXT - 1)[0], 1)
        self.assertEqual(
            validate({"max_completion_tokens": 100}, API_CONTEXT - 100)[0], 100
        )
        for n, extra in ((API_CONTEXT, {}), (API_CONTEXT - 100, {"max_tokens": 101})):
            with self.assertRaises(RequestError) as e:
                validate(extra, n)
            self.assertEqual(e.exception.code, "context_length_exceeded")

    def test_parameters(self):
        self.assertEqual(validate({"temperature": 0}, 12)[1], 0)
        self.assertEqual(validate({"temperature": 1.0, "seed": 502}, 12)[1], 502)
        self.assertEqual(validate({"temperature": 0.7, "seed": 0}, 12)[2], 0.7)
        for payload in (
            {"tools": [{}]},
            {"n": 2},
            {"max_tokens": True},
            {"max_tokens": 1, "max_completion_tokens": 1},
            {"top_p": 0.3},
            {"temperature": float("nan")},
            {"stop": [""]},
        ):
            with self.assertRaises(RequestError):
                validate(payload, 20)

    def test_split_stop(self):
        buf = TextBuffer(["END", "END!", "stop"])
        self.assertEqual(buf.add("answer E"), ("answer ", False))
        self.assertEqual(buf.add("N"), ("", False))
        self.assertEqual(buf.add("D! extra"), ("", True))
        self.assertEqual(buf.add("abc sto"), ("abc ", False))
        self.assertEqual(buf.add("xEN", final=True), ("stoxEN", False))

    def test_text_only(self):
        with self.assertRaises(RequestError):
            render(
                {"messages": [dict(role="user", content=[{"type": "image_url"}])]},
                True,
                None,
            )
        self.assertEqual(render({"prompt": "hi"}, False, None), ("hi", False))
