"""CPU smoke of the two pipelines on a few samples. Numbers are meaningless."""
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, SRC)

from models import TinyCls, TinySeg, verify_prithvi_two_frame  # noqa: E402
from train import train_hab, train_methane  # noqa: E402
from bands import methane_two_frame, hab_to_terramind_s2l2a  # noqa: E402


class SmokeTests(unittest.TestCase):
    def test_two_frame_mapping_on_fake_chip(self):
        chip = np.random.rand(19, 8, 8).astype(np.float32)
        f = methane_two_frame(chip)
        self.assertEqual(f.shape, (6, 2, 8, 8))

    def test_methane_tiny_train_step(self):
        cache = np.random.rand(8, 19, 32, 32).astype(np.float16)
        cache[:, 0] = (cache[:, 0] > 0.9).astype(np.float16)
        meta = pd.DataFrame({"split": ["train"] * 6 + ["validation", "test"]})
        model = TinySeg()
        with tempfile.TemporaryDirectory() as d:
            path = train_methane(model, cache, meta, torch.device("cpu"), d, epochs=1, bs=2, max_steps=2, log=lambda *_: None)
            self.assertTrue(os.path.exists(path))
            x = torch.from_numpy(cache[:2, :19].astype(np.float32))
            y = model(x)
            self.assertEqual(tuple(y.shape), (2, 1, 32, 32))

    def test_hab_tiny_train_step(self):
        tiles = (np.random.rand(8, 12, 32, 32) * 1000).astype(np.uint16)
        split = pd.DataFrame({"split": ["train"] * 6 + ["val", "test"], "tile_is_hab": [0, 1, 0, 1, 0, 1, 0, 1]})
        model = TinyCls(12)
        with tempfile.TemporaryDirectory() as d:
            path = train_hab(model, tiles, split, torch.device("cpu"), d, epochs=1, bs=2, max_steps=2, log=lambda *_: None)
            self.assertTrue(os.path.exists(path))
        t = hab_to_terramind_s2l2a(tiles[0])
        self.assertEqual(t.shape[0], 12)

    def test_prithvi_two_frame_forward_cpu(self):
        try:
            import terratorch  # noqa: F401
        except Exception:
            self.skipTest("terratorch not installed")
        findings = verify_prithvi_two_frame(device="cpu", pretrained=False)
        self.assertTrue(findings.get("ok"), findings)
        self.assertEqual(findings.get("output_shape"), [1, 1, 200, 200])


if __name__ == "__main__":
    unittest.main()
