"""Methane metrics that reuse colab/methane_fullres.py and colab/synplume.py.

The 20 m IoU path is the same as mf.predict_counts: 2x2-mean-pool probabilities,
pool the 10 m mask with the >=0.5 rule, then micro-average tp/fp/fn.
Scene scores match synplume.scene_scores / the assignment definition.
"""
from __future__ import annotations

import sys

import numpy as np
import torch
import torch.nn.functional as F

from paths import COLAB, FC

for p in (COLAB, FC, FC / "notebooks"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
# Colab notebooks write methane_fullres.py into the working directory.
if os_cwd := __import__("os").getcwd():
    if os_cwd not in sys.path:
        sys.path.insert(0, os_cwd)

import methane_fullres as mf  # noqa: E402
import synplume as sp  # noqa: E402


def seen_unseen_map(l0):
    """Same rule as src/score_seen_unseen.py: seen = same site name AND emission within 1 km of a train chip."""
    import pandas as pd

    tr = l0[l0.split == "train"]
    te = l0[l0.split == "test"]

    def hav(a, b, c, d):
        p = np.pi / 180
        x = np.sin((c - a) * p / 2) ** 2 + np.cos(a * p) * np.cos(c * p) * np.sin((d - b) * p / 2) ** 2
        return 2 * 6371.0 * np.arcsin(np.sqrt(x))

    seen = {}
    for _, r in te.iterrows():
        m = tr["site:location_name"].values == r["site:location_name"]
        dd = hav(r["emission:lat"], r["emission:lon"], tr["emission:lat"].values, tr["emission:lon"].values)
        seen[r["id"]] = bool((m & (dd <= 1.0)).any())
    return seen


def iou_from_counts(tp, fp, fn):
    den = tp + fp + fn
    return float(tp / den) if den else float("nan")


@torch.no_grad()
def logits_onnx(session, x8):
    """x8: (B,8,200,200) float32. Released fr_neg ONNX is static batch 1."""
    outs = []
    for i in range(x8.shape[0]):
        inp = x8[i : i + 1]
        outs.append(session.run(["plume_logits"], {"reflectance": inp})[0])
    return np.concatenate(outs, 0)


def accumulate_iou_20m(prob_10m, mask_10m, thr=0.5):
    """prob_10m, mask_10m: (N,1,200,200) float. Returns tp, fp, fn on the 20 m grid."""
    p = torch.as_tensor(prob_10m, dtype=torch.float32)
    y = torch.as_tensor(mask_10m, dtype=torch.float32)
    pp = F.avg_pool2d(p, 2)
    yy = F.avg_pool2d(y, 2) >= 0.5
    b = pp >= thr
    tp = int((b & yy).sum())
    fp = int((b & ~yy).sum())
    fn = int((~b & yy).sum())
    return tp, fp, fn


def chip_iou_rows(prob_10m, mask_10m, thr=0.5):
    """Per-chip 20 m tp/fp/fn for bootstrap."""
    p = torch.as_tensor(prob_10m, dtype=torch.float32)
    y = torch.as_tensor(mask_10m, dtype=torch.float32)
    pp = F.avg_pool2d(p, 2)
    yy = F.avg_pool2d(y, 2) >= 0.5
    b = pp >= thr
    tp = (b & yy).flatten(1).sum(1).cpu().numpy()
    fp = (b & ~yy).flatten(1).sum(1).cpu().numpy()
    fn = (~b & yy).flatten(1).sum(1).cpu().numpy()
    return tp, fp, fn


def scene_score_20m(prob_10m):
    p = torch.as_tensor(prob_10m, dtype=torch.float32)
    return F.avg_pool2d(p, 2).flatten(1).amax(1).cpu().numpy()


def hit_mask_20m(prob_10m, mask_10m):
    """score_in: max pooled probability inside the 20 m plume mask (synplume.scene_scores)."""
    p = torch.as_tensor(prob_10m, dtype=torch.float32)
    y = torch.as_tensor(mask_10m, dtype=torch.float32)
    pp = F.avg_pool2d(p, 2)
    yy = F.avg_pool2d(y, 2) >= 0.5
    return torch.where(yy, pp, torch.zeros_like(pp)).flatten(1).amax(1).cpu().numpy()


def bootstrap_iou(tp, fp, fn, groups, n=1000, seed=0):
    """Percentile CI of micro IoU, resampling clusters (sites) with replacement."""
    tp, fp, fn = np.asarray(tp), np.asarray(fp), np.asarray(fn)
    groups = np.asarray(groups)
    u, inv = np.unique(groups, return_inverse=True)
    if len(u) < 2 or n <= 0:
        return [float("nan"), float("nan")]
    members = [np.where(inv == c)[0] for c in range(len(u))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        rows = np.concatenate([members[c] for c in rng.integers(0, len(u), len(u))])
        vals.append(iou_from_counts(tp[rows].sum(), fp[rows].sum(), fn[rows].sum()))
    return [float(np.nanquantile(vals, 0.025)), float(np.nanquantile(vals, 0.975))]


def bootstrap_rate(flags, groups, n=1000, seed=0):
    flags = np.asarray(flags, dtype=np.float64)
    groups = np.asarray(groups)
    u, inv = np.unique(groups, return_inverse=True)
    if len(u) < 2 or n <= 0:
        return [float("nan"), float("nan")]
    members = [np.where(inv == c)[0] for c in range(len(u))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        rows = np.concatenate([members[c] for c in rng.integers(0, len(u), len(u))])
        vals.append(float(flags[rows].mean()) if len(rows) else float("nan"))
    return [float(np.nanquantile(vals, 0.025)), float(np.nanquantile(vals, 0.975))]


def pick_val_threshold(prob_10m, mask_10m, grid=None):
    """Val-calibrated pixel threshold: max 20 m IoU on mf.THRS (0.05-0.95)."""
    grid = mf.THRS if grid is None else np.asarray(grid)
    best_t, best_iou = 0.5, -1.0
    curve = {}
    for t in grid:
        tp, fp, fn = accumulate_iou_20m(prob_10m, mask_10m, thr=float(t))
        iou = iou_from_counts(tp, fp, fn)
        curve[float(t)] = iou
        if iou > best_iou:
            best_iou, best_t = iou, float(t)
    return best_t, curve


def evaluate_onnx_split(session, X, idx, batch_log=50):
    """Run fr_neg ONNX on cache chips `idx`. Returns 10 m probabilities and masks."""
    idx = np.asarray(idx)
    probs, masks = [], []
    for s in range(0, len(idx), 1):
        j = int(idx[s])
        chip = np.asarray(X[j, : mf.NCH_BASIC], dtype=np.float32)
        x = mf.eval_batch(torch.from_numpy(chip[None]))[0].numpy()
        logits = logits_onnx(session, x)
        probs.append(1.0 / (1.0 + np.exp(-logits)))
        masks.append((chip[None, 0:1] >= 0.5).astype(np.float32))
        if batch_log and (s + 1) % batch_log == 0:
            print(f"  onnx {s + 1}/{len(idx)}", flush=True)
    return np.concatenate(probs, 0), np.concatenate(masks, 0)


# re-export reused helpers so notebooks import one module
thr_at_fa = sp.thr_at_fa
operating_points = sp.operating_points
THRS = mf.THRS
NCH_BASIC = mf.NCH_BASIC
