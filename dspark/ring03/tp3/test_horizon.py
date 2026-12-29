import unittest
from horizon import REPLY, pack, unpack, layout, select, boundaries


def scores(k, weak=False):
    return (
        list(range(101, 101 + k))
        + [99, 98, 97]
        + (
            [0.42] * k + [0.31, 0.17, 0.95]
            if weak
            else [0.998] * k + [0.001, 0.0001, 0.9]
        )
    )


class Horizon(unittest.TestCase):
    def test_width_checks_reject_wrong_probe(self):
        from shape_report import check_probe, first_difference

        samples = [
            dict(initial=i, rows=n, kind=k, vote=4, changed_from_one=0)
            for i in (8, 12, 16)
            for n in (8, 12, 16)
            for k in ("one", "line", "fork", "repeat")
        ]
        self.assertEqual(check_probe(samples), [4] * 36)
        samples[-1]["changed_from_one"] = 1
        with self.assertRaises(AssertionError):
            check_probe(samples)
        with self.assertRaises(AssertionError):
            check_probe(samples[:-1])
        self.assertEqual(first_difference([2, 3, 4], [2, 3, 5]), 2)

    def test_recorded_second_choice(self):
        from early_report import check
        from early import propose

        ids = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
        p = [0.99, 0.51, 0.91, 0.90, 0.33, 0.1, 0.11, 0.004, 0.003, 0.83, 0.47, 0.05]
        first = (ids[:11], p[:10])
        paths = propose("second", 9, *first)
        second = propose("second", 9, ids, p)
        r = dict(
            prompt=[1],
            variant="second",
            ids=[9, 9, 10, 20, 25],
            offers=[first, (ids, p)],
            prefill=[dict(position=1, emitted=[9], proposed=[s[1:] for s in paths])],
            steps=[
                dict(
                    position=1,
                    paths=paths,
                    rows=8,
                    choices=[9] * 8,
                    winner=0,
                    emitted=[9],
                    committed=1,
                    proposed=[s[1:] for s in second],
                ),
                dict(
                    position=2,
                    paths=second,
                    rows=8,
                    choices=[10, 20, 13, 14, 15, 10, 20, 25],
                    winner=1,
                    emitted=[10, 20, 25],
                    committed=3,
                    proposed=[],
                ),
            ],
        )
        frames = [[1, 0, 1, 1, 7, 0, 1], [2, 1, 1, 1, 6, 0, 1]]
        self.assertEqual(check(r, frames, 0), 2)
        r["steps"][1]["choices"][6] = 2
        with self.assertRaises(AssertionError):
            check(r, frames, 0)

    def test_second_guess_requires_shared_draws(self):
        from early import propose

        ids = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
        p = [0.99, 0.51, 0.91, 0.90, 0.33, 0.1, 0.11, 0.004, 0.003, 0.83, 0.47, 0.05]
        paths = propose("second", 9, ids, p)
        self.assertEqual(paths, [[9, 10, 11, 12, 13], [9, 10, 20]])
        choices = [10, 20, 13, 14, 15, 10, 20, 25]
        self.assertEqual(select(paths, choices, 5), (1, 5, [10, 20, 25]))
        for i in (5, 6):
            changed = choices.copy()
            changed[i] = 0
            self.assertEqual(select(paths, changed, 5), (0, 0, [10, 20]))
        p[:3] = [0.65, 0.5, 0.01]
        p[7:11] = [0.19, 0.06, 0.21, 0.48]
        paths = propose("second", 9, ids, p)
        self.assertEqual(paths, [[9, 10, 11], [9, 10, 20], [9, 17]])
        self.assertEqual(
            select(paths, [10, 20, 15, 10, 20, 22, 10, 25], 5), (1, 3, [10, 20, 22])
        )
        self.assertEqual(
            select(paths, [17, 20, 15, 17, 20, 22, 17, 25], 5), (2, 6, [17, 25])
        )

    def test_audit_rejects_stale_decision_and_incorrect_winner(self):
        from horizon_report import verify_one

        values = scores(15, True)
        rows, paths = layout("wide12", 1, values)
        frame = dict(
            seq=1,
            pos=0,
            count=3,
            seed=33,
            arm="wide12",
            winner=0,
            anchor=1,
            hit=False,
            rows=rows,
            paths=paths,
            prepared=0,
            values=values,
            reply_ns=1000,
        )
        choice = [99] + [11] * 8 + [99, 98, 77]
        r = dict(
            prompt=[1, 2, 3],
            variant="wide12",
            seed=33,
            ids=[1, 99, 98, 77],
            prefill=[dict(position=3, emitted=[1], proposed=[p[1:] for p in paths])],
            steps=[
                dict(
                    position=3,
                    rows=rows,
                    paths=paths,
                    choices=choice,
                    emitted=[99, 98, 77],
                    winner=1,
                    committed=3,
                    proposed=[],
                )
            ],
        )
        self.assertEqual(verify_one(r, [frame], 0), 1)
        for override in (dict(hit=True), dict(pos=1), dict(seq=2), dict(anchor=2)):
            with self.assertRaises(AssertionError):
                verify_one(r, [dict(frame, **override)], 0)
        r["steps"][0]["winner"] = 0
        with self.assertRaises(AssertionError):
            verify_one(r, [frame], 0)

    def test_protocol(self):
        for rows in (8, 12, 16):
            for weak in (False, True):
                n, paths = layout(f"wide{rows}", 4000, scores(15, weak))
                self.assertEqual((n, len(paths)), (rows, 1 + weak))
                self.assertEqual(sum(map(len, paths)), n)
                words = REPLY.unpack(pack(73, n, paths))
                self.assertEqual(unpack(words, 73, 4000), (n, paths))
                with self.assertRaises(ValueError):
                    unpack(words, 72, 4000)

    def test_branch_and_budget(self):
        for rows in (8, 12, 16):
            for weak in (False, True):
                _, paths = layout(f"wide{rows}", 1, scores(15, weak))
                for j, path in enumerate(paths):
                    offset = sum(map(len, paths[:j]))
                    for n in range(1, len(path) + 1):
                        choices = [-1] * rows
                        expected = path[1:n] + [77]
                        choices[0] = expected[0]
                        choices[offset : offset + n] = expected
                        want = (j, offset) if n > 1 else (0, 0)
                        self.assertEqual(
                            select(paths, choices, rows), (*want, expected)
                        )
                        self.assertEqual(select(paths, choices, 1)[2], expected[:1])
                        if j and n > 1:
                            choices[offset] = 88
                            self.assertEqual(
                                select(paths, choices, rows), (0, 0, expected[:1])
                            )

    def test_prefixes(self):
        for weak in (False, True):
            _, paths = layout("overlap", 1, scores(7, weak))
            futures = dict(boundaries(paths))
            self.assertEqual(len(futures), 1 + sum(len(p) - 1 for p in paths))
            for (j, n), prefix in futures.items():
                self.assertEqual(prefix, paths[j][:n])
                self.assertLessEqual(n + 7, 15)

    def test_dynamic(self):
        self.assertEqual(layout("adaptive", 1, scores(15, True))[0], 8)
        self.assertEqual(layout("adaptive", 1, scores(15))[0], 16)
        middle = scores(15)
        middle[18 + 11 :] = [0.01] * 4 + [0.001, 0.0001, 0.9]
        self.assertEqual(layout("adaptive", 1, middle)[0], 12)

    def test_noise_transitions(self):
        from long_policy import RollingNoise, block
        import torch

        stream = RollingNoise(15, "cpu", 2, width=16)
        try:
            for start, width in [
                (127, 1),
                (128, 16),
                (144, 8),
                (149, 12),
                (161, 16),
                (177, 16),
                (182, 16),
            ]:
                expected = stream._convert(block(15, start, width, 2))
                self.assertTrue(torch.equal(stream[start : start + width], expected))
        finally:
            stream.close()
