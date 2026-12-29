import unittest

import torch
from stable_index import choose, unpack, values, per_token_pages


class TieTests(unittest.TestCase):
    def test_multiquery_pages(self):
        pages = torch.arange(32, dtype=torch.int32).view(2, 16)
        ids = torch.tensor([0] * 13 + [1] * 3, dtype=torch.int32)
        kw = dict(page_table=pages, request_ids=ids)
        expanded = per_token_pages(kw, 16)
        self.assertTrue(
            torch.equal(
                expanded, torch.cat((pages[:1].expand(13, -1), pages[1:].expand(3, -1)))
            )
        )
        self.assertIs(per_token_pages(dict(page_table=expanded), 16), expanded)
        with self.assertRaises(ValueError):
            per_token_pages(dict(page_table=pages), 16)
        with self.assertRaises((IndexError, RuntimeError)):
            per_token_pages(dict(kw, request_ids=ids + 1), 16)

    def test_packed_group_scales_and_lane_order(self):
        packed = torch.tensor(
            [0x21, 0x43, 0x65, 0x87, 0xA9, 0xCB, 0xED, 0x0F] * 8, dtype=torch.uint8
        )
        scales = torch.tensor([127, 126, 128, 127], dtype=torch.uint8)
        actual = unpack(packed, scales, values("cpu")).float()
        row = [0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6, 0] * 2
        self.assertEqual(actual.tolist(), [x * m for m in (1, 0.5, 2, 1) for x in row])

    def test_replace_only_cutoff_ties(self):
        pos = torch.arange(520, dtype=torch.int32)
        scores = -pos.float().repeat(4, 1)
        scores[:, 511:513] = -511
        offered = pos[:512].repeat(4, 1)
        offered[0, -1] = 512
        offered[1, -1] = 513
        offered[2, 15:] = -1
        offered[3, :] = -1
        chosen, ok = choose(scores, torch.tensor([520, 520, 15, 0]), pos, offered)
        self.assertEqual(ok.tolist(), [True, False, True, True])
        self.assertTrue(torch.equal(chosen[0], pos[:512]))
        self.assertTrue(torch.equal(chosen[2:], offered[2:]))

    def test_orders_logical_positions_after_selection(self):
        pos = torch.arange(1024, dtype=torch.int32)
        scores = pos.float()[None, :]
        desired = pos[1:513].view(1, -1)
        selected, equal = choose(scores, torch.tensor([513]), pos, desired)
        self.assertTrue(torch.equal(selected, desired))
        self.assertTrue(bool(equal[0]))
