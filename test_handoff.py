import socket
import unittest
from concurrent.futures import ThreadPoolExecutor

import handoff


class HandoffTests(unittest.TestCase):
    def test_round_trip(self):
        frames = handoff.messages(1, False, 8192, 13)
        with ThreadPoolExecutor(max_workers=1) as executor:
            a, b = socket.socketpair()
            with a, b:
                a.settimeout(2)
                b.settimeout(2)
                peer = executor.submit(handoff.exchange, b, False, frames, 3)
                samples = handoff.exchange(a, True, frames, 3)
                self.assertEqual(peer.result(), [])
                self.assertEqual(len(samples), 10)
                self.assertTrue(all(x > 0 for x in samples))

    def test_single_bit_corruption(self):
        a, b = socket.socketpair()
        with a, b:
            data = bytes(8192)
            a.sendall(data[:-1] + b"\x01")
            with self.assertRaisesRegex(ValueError, "activation mismatch"):
                handoff.exchange(b, False, [(data, bytes(4))], 0)

    def test_wrong_reply(self):
        a, b = socket.socketpair()
        with a, b:
            a.sendall(b"oops")
            with self.assertRaisesRegex(ValueError, "bad token"):
                handoff.exchange(b, True, [(bytes(4), bytes(4))], 0)

    def test_truncation(self):
        a, b = socket.socketpair()
        with a, b:
            a.sendall(b"short")
            a.shutdown(socket.SHUT_WR)
            with self.assertRaisesRegex(EOFError, "5/8"):
                handoff.receive(b, memoryview(bytearray(8)))

    def test_nearest_rank(self):
        self.assertEqual(handoff.summary([i*1000 for i in range(100, 0, -1)]),
                         {"p50_us": 50, "p95_us": 95, "p99_us": 99})


if __name__ == "__main__":
    unittest.main()
