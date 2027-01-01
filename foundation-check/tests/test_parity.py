"""Reproduce published baseline numbers with the new eval path.

Methane: fr_neg ONNX, test 20 m IoU at 0.5 = 0.521 / 0.543 / 0.435 (rounded to 3 d.p.).
HAB: small CNN ONNX, test accuracy 0.863 at the published val threshold.

Set FC_METHANE_CACHE, FC_METHANE_META, FC_METHANE_L0, FC_FR_NEG_ONNX,
FC_HAB_CACHE, FC_HAB_SPLIT, FC_HAB_ONNX to override default /tmp locations.
"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, SRC)
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "colab"))

from methane_eval import (  # noqa: E402
    accumulate_iou_20m,
    evaluate_onnx_split,
    iou_from_counts,
    seen_unseen_map,
)
from hab_eval import evaluate_split, onnx_scores  # noqa: E402

FR_ONNX = os.environ.get("FC_FR_NEG_ONNX", "/tmp/fc-data/onnx/methane_fr_neg.onnx")
M_CACHE = os.environ.get("FC_METHANE_CACHE", "/tmp/fc-data/methane/cache10m_vt.npy")
M_META = os.environ.get("FC_METHANE_META", "/tmp/fc-data/methane/meta_vt.csv")
M_L0 = os.environ.get("FC_METHANE_L0", "/tmp/fc-data/methane/methaneset-s2-finetune/.tacocat/level0.parquet")
HAB_ONNX = os.environ.get("FC_HAB_ONNX", "/tmp/fc-data/onnx/hab_small_cnn.onnx")
HAB_CACHE = os.environ.get("FC_HAB_CACHE", "/tmp/fc-data/hab/tiles_u16.npy")
HAB_SPLIT = os.environ.get("FC_HAB_SPLIT", os.path.join(SRC, "hab_split.csv"))


def _have(*paths):
    return all(os.path.exists(p) for p in paths)


class ParityTests(unittest.TestCase):
    def test_fr_neg_iou(self):
        if not _have(FR_ONNX, M_CACHE, M_META, M_L0):
            self.skipTest("methane ONNX or cache missing")
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        sess = ort.InferenceSession(FR_ONNX, so, providers=["CPUExecutionProvider"])
        X = np.load(M_CACHE, mmap_mode="r")
        meta = pd.read_csv(M_META)
        l0 = pd.read_parquet(M_L0)
        seen = seen_unseen_map(l0)
        te = np.where(meta.split == "test")[0]
        print("running fr_neg ONNX on", len(te), "test chips", flush=True)
        prob, mask = evaluate_onnx_split(sess, X, te)
        ids = meta.id.values[te]
        groups = {
            "all": np.ones(len(te), bool),
            "seen": np.array([seen[i] for i in ids]),
            "unseen": np.array([not seen[i] for i in ids]),
        }
        expect = {"all": 0.521, "seen": 0.543, "unseen": 0.435}
        got = {}
        for name, sel in groups.items():
            tp, fp, fn = accumulate_iou_20m(prob[sel], mask[sel], thr=0.5)
            got[name] = iou_from_counts(tp, fp, fn)
            print(name, "n", int(sel.sum()), "iou", round(got[name], 6), flush=True)
            self.assertAlmostEqual(got[name], expect[name], places=3)

    def test_hab_small_cnn_accuracy(self):
        if not _have(HAB_ONNX, HAB_CACHE, HAB_SPLIT):
            self.skipTest("HAB ONNX or cache missing")
        import onnxruntime as ort

        sess = ort.InferenceSession(HAB_ONNX, providers=["CPUExecutionProvider"])
        tiles = np.load(HAB_CACHE, mmap_mode="r")
        d = pd.read_csv(HAB_SPLIT)
        va = np.where(d.split == "val")[0]
        te = np.where(d.split == "test")[0]
        pv = onnx_scores(sess, tiles, va)
        pt = onnx_scores(sess, tiles, te)
        # evaluate_split expects scores aligned to the full split table
        scores_val = pv
        scores_test = pt
        # rebuild by writing into arrays of length n? evaluate_split indexes by split masks
        # so pass full-length arrays
        full_val = np.zeros(len(d), np.float32)
        full_test = np.zeros(len(d), np.float32)
        # simpler: call metrics after picking threshold on val scores only
        from hab_eval import pick_threshold, metrics

        y = d.tile_is_hab.astype(int).values
        thr = pick_threshold(y[va], pv)
        m = metrics(y[te], pt, d.kind.values[te], thr)
        print("hab small thr", thr, "acc", m["accuracy"], "auroc", m["auroc"], flush=True)
        self.assertAlmostEqual(m["accuracy"], 0.863, places=3)
        self.assertAlmostEqual(thr, 0.5872765779495239, places=5)


if __name__ == "__main__":
    unittest.main()
