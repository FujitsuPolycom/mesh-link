"""No model or GPU required. Run with python -B -m unittest test_pipeline."""

import socket
import struct
import unittest
from lab_draft import can_reuse, receive, pack_ids


class PipelineTests(unittest.TestCase):
    def test_only_contiguous_full_acceptance_with_matching_bonus(self):
        good = dict(
            first=137,
            n=6,
            rejected=0,
            sampled=6,
            anchor=73,
            pending=137,
            predicted=73,
            enabled=True,
        )
        self.assertTrue(can_reuse(**good))
        for key, value in dict(
            first=0,
            n=5,
            rejected=1,
            sampled=5,
            anchor=72,
            pending=138,
            predicted=74,
            enabled=False,
        ).items():
            with self.subTest(key=key):
                self.assertFalse(can_reuse(**{**good, key: value}))
        self.assertFalse(can_reuse(**{**good, "first": 0, "pending": 0}))

    def test_every_token_crosses_two_bf16_channels_exactly(self):
        # All integers with absolute value <=256 are exact BF16 values.
        for start in range(0, 129280, 7):
            tokens = list(range(start, min(129280, start + 7)))
            channels = pack_ids(tokens)
            self.assertLessEqual(len(channels), 16)
            self.assertTrue(all(abs(v) <= 256 for v in channels))
            self.assertEqual(
                [
                    low + 256 * (high + 252)
                    for low, high in zip(channels[::2], channels[1::2], strict=True)
                ],
                tokens,
            )
        for bad in (-1, 129280):
            with self.assertRaises(ValueError):
                pack_ids([bad])

    def test_coalesced_responses(self):
        a, b = socket.socketpair()
        with a, b:
            a.sendall(struct.pack("<13i", 3, 1, 2, 3, 4, 5, 3, 6, 7, 8, 9, 10, 129279))
            self.assertEqual(receive(b, 3, 5), [1, 2, 3, 4, 5])
            self.assertEqual(receive(b, 3, 6), [6, 7, 8, 9, 10, 129279])

    def test_bad_id_or_sequence(self):
        for seq, token in [(1, 2), (2, -1), (2, 129280)]:
            a, b = socket.socketpair()
            with a, b:
                a.sendall(struct.pack("<2i", seq, token))
                with self.assertRaises(ValueError):
                    receive(b, 2, 1)

    def test_partial_frame(self):
        a, b = socket.socketpair()
        with a, b:
            a.sendall(b"partial")
            a.shutdown(socket.SHUT_WR)
            with self.assertRaises(EOFError):
                receive(b, 1, 6)
