"""CPU test of the Adelaide scoring path on a synthetic tile. No scene download."""
import os
import sys
import unittest

import numpy as np
import torch
import torch.nn as nn

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, SRC)

from adelaide_scenes import apply_raw_offset, category_from_tile, score_raw_tiles  # noqa: E402
from bands import hab_to_terramind_s2l2a  # noqa: E402


class _Tiny(nn.Module):
    def forward(self, tiles):
        # mean of B02 after the wrapper; HabTerraMind is not required for this path test
        x = tiles.float()
        return x[:, 1].mean(dim=(1, 2)) / 10000.0


class AdelaideScoreTests(unittest.TestCase):
    def test_offset_adds_1000_to_nonzero(self):
        tile = np.zeros((12, 4, 4), np.uint16)
        tile[1] = 400
        tile[1, 0, 0] = 0
        tile[11] = 6
        raw = apply_raw_offset(tile)
        self.assertEqual(int(raw[1, 0, 0]), 0)
        self.assertEqual(int(raw[1, 1, 1]), 1400)
        self.assertEqual(int(raw[11, 0, 0]), 6)

    def test_water_category(self):
        tile = np.zeros((12, 8, 8), np.uint16)
        tile[1] = 500
        tile[11] = 6
        cat, wf, cf, lf, nod = category_from_tile(tile)
        self.assertEqual(cat, "water")
        self.assertGreaterEqual(wf, 0.5)

    def test_score_synthetic_tile(self):
        tile = np.zeros((12, 256, 256), np.uint16)
        tile[:11] = 1200
        tile[11] = 6
        raw = apply_raw_offset(tile)
        mapped = hab_to_terramind_s2l2a(raw)
        self.assertEqual(mapped.shape[0], 12)
        p = score_raw_tiles(_Tiny(), [raw], device="cpu", batch=1)
        self.assertEqual(p.shape, (1,))
        self.assertTrue(np.isfinite(p[0]))
        self.assertGreater(p[0], 0.0)
        self.assertLess(p[0], 1.0)


if __name__ == "__main__":
    unittest.main()
