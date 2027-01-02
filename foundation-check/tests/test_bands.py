"""Band-mapping unit tests. No dataset download required."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, ROOT)

from bands import (  # noqa: E402
    HAB_TO_TERRAMIND,
    METHANE_BAND_NAMES,
    PRITHVI_HLS_NAMES,
    PRITHVI_TO_METHANE,
    TERRAMIND_B09_INDEX,
    hab_to_terramind_s2l2a,
    methane_pair_8ch,
    methane_two_frame,
    prithvi_standardize,
)


class BandTests(unittest.TestCase):
    def test_prithvi_hls_matches_methane_six(self):
        self.assertEqual(list(PRITHVI_TO_METHANE.values()), METHANE_BAND_NAMES)
        self.assertEqual(PRITHVI_HLS_NAMES[0], "BLUE")
        self.assertEqual(PRITHVI_TO_METHANE["NIR_NARROW"], "B8A")
        self.assertEqual(PRITHVI_TO_METHANE["SWIR_2"], "B12")

    def test_methane_8ch_uses_ref_swir_only(self):
        chip = np.arange(19 * 2 * 2, dtype=np.float32).reshape(19, 2, 2)
        x = methane_pair_8ch(chip)
        self.assertEqual(x.shape, (8, 2, 2))
        np.testing.assert_array_equal(x[:6], chip[1:7])
        np.testing.assert_array_equal(x[6:], chip[11:13])  # bg0 B11, B12

    def test_two_frame_is_target_then_bg0(self):
        chip = np.random.rand(19, 4, 4).astype(np.float32)
        f = methane_two_frame(chip)
        self.assertEqual(f.shape, (6, 2, 4, 4))
        np.testing.assert_array_equal(f[:, 0], chip[1:7])
        np.testing.assert_array_equal(f[:, 1], chip[7:13])

    def test_hab_b09_fill_and_order(self):
        tile = np.zeros((12, 2, 2), np.uint16)
        for i in range(11):
            tile[i] = i + 1
        tile[11] = 6  # SCL
        out = hab_to_terramind_s2l2a(tile, b09_fill="zero")
        self.assertEqual(out.shape, (12, 2, 2))
        np.testing.assert_array_equal(out[0:9], tile[0:9].astype(np.float32))
        self.assertTrue(np.all(out[TERRAMIND_B09_INDEX] == 0))
        np.testing.assert_array_equal(out[10], tile[9].astype(np.float32))  # B11
        np.testing.assert_array_equal(out[11], tile[10].astype(np.float32))  # B12
        self.assertEqual(HAB_TO_TERRAMIND["B8A"], "NIR_NARROW")
        self.assertNotIn("B09", HAB_TO_TERRAMIND)

    def test_standardize_shape(self):
        x = np.ones((1, 6, 2, 3, 3), np.float32) * 0.1
        z = prithvi_standardize(x)
        self.assertEqual(z.shape, x.shape)


if __name__ == "__main__":
    unittest.main()
