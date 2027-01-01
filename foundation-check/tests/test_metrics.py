"""Metric helpers: scene score definition, HAB threshold picker, Adelaide Jaccard parity."""
import json
import os
import sys
import unittest

import numpy as np
import pandas as pd

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, SRC)
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "colab"))

from hab_eval import pick_threshold, metrics  # noqa: E402
from methane_eval import accumulate_iou_20m, hit_mask_20m, scene_score_20m  # noqa: E402
from adelaide import coastal_and_persistence  # noqa: E402


class MetricTests(unittest.TestCase):
    def test_scene_score_is_max_avg_pool(self):
        p = np.zeros((1, 1, 4, 4), np.float32)
        p[0, 0, 0, 0] = 1.0
        p[0, 0, 0, 1] = 1.0
        p[0, 0, 1, 0] = 1.0
        p[0, 0, 1, 1] = 1.0
        s = scene_score_20m(p)
        self.assertAlmostEqual(float(s[0]), 1.0)

    def test_hit_requires_overlap_with_mask(self):
        p = np.zeros((1, 1, 4, 4), np.float32)
        y = np.zeros((1, 1, 4, 4), np.float32)
        p[0, 0, 0, 0] = 0.9
        # plume mask elsewhere
        y[0, 0, 3, 3] = 1.0
        hit = hit_mask_20m(p, y)
        self.assertLess(float(hit[0]), 0.5)
        y[0, 0, :2, :2] = 1.0  # one 20 m label pixel after the >=0.5 pool rule
        hit = hit_mask_20m(p, y)
        self.assertGreater(float(hit[0]), 0.2)

    def test_iou_perfect(self):
        y = np.zeros((1, 1, 4, 4), np.float32)
        y[0, 0, :2, :2] = 1.0
        p = y.copy()
        tp, fp, fn = accumulate_iou_20m(p, y, thr=0.5)
        self.assertEqual((tp, fp, fn), (1, 0, 0))

    def test_hab_threshold_picks_val_balanced_accuracy(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.8, 0.9])
        t = pick_threshold(y, p)
        m = metrics(y, p, np.array(["nonHAB", "nonHAB", "HAB", "HAB"]), t)
        self.assertEqual(m["accuracy"], 1.0)

    def test_adelaide_published_csvs_if_present(self):
        hab = "/tmp/hab-tile-se2"
        if not os.path.isdir(os.path.join(hab, "adelaide-2026", "scenes")):
            self.skipTest("HAB repo clone not present")
        pub_c = pd.read_csv(os.path.join(hab, "adelaide-2026", "flag_coastal_fraction.csv"))
        pub_j = pd.read_csv(os.path.join(hab, "adelaide-2026", "flag_persistence_across_dates.csv"))
        for key, col, eval_name in [
            ("r18ben", "p_r18ben_raw", "r18ben_nomask_d2"),
            ("small", "p_small_raw", "small_nomask_d2"),
        ]:
            thr = json.load(open(os.path.join(hab, "results", f"eval_{eval_name}.json")))["threshold_from_val"]
            c, j = coastal_and_persistence(os.path.join(hab, "adelaide-2026", "scenes"), col, thr, model_name=key)
            pc = pub_c[pub_c.model == key].reset_index(drop=True)
            pj = pub_j[pub_j.model == key].reset_index(drop=True)
            np.testing.assert_allclose(c.frac_flagged_coastal.fillna(-1), pc.frac_flagged_coastal.fillna(-1))
            self.assertEqual(list(j.jaccard), list(pj.jaccard))


if __name__ == "__main__":
    unittest.main()
