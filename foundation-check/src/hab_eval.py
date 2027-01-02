"""HAB metrics matching grok-sibot/hab-tile-se2 src/evaluate.py.

Threshold = argmax balanced accuracy on VAL (all negatives including distractors).
CIs: percentile bootstrap over location groups (distractor tiles are their own group),
2,000 resamples, seed 0. Same sklearn metrics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)


def pick_threshold(y_val, p_val):
    grid = np.unique(np.concatenate([np.asarray(p_val, np.float64), [0.5]]))
    scores = [balanced_accuracy_score(y_val, p_val >= t) for t in grid]
    return float(grid[int(np.argmax(scores))])


def metrics(yy, pp, kind, t):
    yy = np.asarray(yy)
    pp = np.asarray(pp)
    kind = np.asarray(kind)
    pr = pp >= t
    m = {}
    m["n"] = int(len(yy))
    m["accuracy"] = float(accuracy_score(yy, pr))
    m["balanced_accuracy"] = float(balanced_accuracy_score(yy, pr))
    m["f1"] = float(f1_score(yy, pr))
    m["auroc"] = float(roc_auc_score(yy, pp))
    m["recall_hab"] = float(pr[yy == 1].mean()) if (yy == 1).any() else float("nan")
    for k in ["nonHAB", "clouds", "land"]:
        s = kind == k
        m[f"fpr_{k}"] = float(pr[s].mean()) if s.any() else float("nan")
    w = np.isin(kind, ["HAB", "nonHAB"])
    m["auroc_water_only"] = float(roc_auc_score(yy[w], pp[w])) if w.any() and len(np.unique(yy[w])) == 2 else float("nan")
    m["balanced_accuracy_water_only"] = (
        float(balanced_accuracy_score(yy[w], pr[w])) if w.any() else float("nan")
    )
    m["accuracy_water_only"] = float(accuracy_score(yy[w], pr[w])) if w.any() else float("nan")
    return m


def bootstrap_cis(y, p, kind, groups, thr, n=2000, seed=0):
    y = np.asarray(y)
    p = np.asarray(p)
    kind = np.asarray(kind)
    g = np.asarray(groups).astype(int).copy()
    g[g < 0] = -1 - np.arange((g < 0).sum())
    ug = np.unique(g)
    rng = np.random.default_rng(seed)
    pos = {u: np.where(g == u)[0] for u in ug}
    boots = []
    for _ in range(n):
        sel = np.concatenate([pos[u] for u in rng.choice(ug, len(ug))])
        if len(np.unique(y[sel])) < 2:
            continue
        boots.append(metrics(y[sel], p[sel], kind[sel], thr))
    keys = [k for k in boots[0] if k != "n"]
    ci = {k: [float(np.nanpercentile([b[k] for b in boots], 2.5)), float(np.nanpercentile([b[k] for b in boots], 97.5))] for k in keys}
    return ci, int(len(ug)), len(boots)


def evaluate_split(split_csv, scores_val, scores_test, boot=2000):
    d = pd.read_csv(split_csv)
    y = d.tile_is_hab.astype(int).values
    va = np.where(d.split == "val")[0]
    te = np.where(d.split == "test")[0]
    thr = pick_threshold(y[va], scores_val)
    kt, kv = d.kind.values[te], d.kind.values[va]
    res = {
        "threshold_from_val": thr,
        "val": metrics(y[va], scores_val, kv, thr),
        "test": metrics(y[te], scores_test, kt, thr),
        "test_at_0.5": metrics(y[te], scores_test, kt, 0.5),
    }
    ci, n_g, n_b = bootstrap_cis(y[te], scores_test, kt, d.group.values[te], thr, n=boot, seed=0)
    res["test_ci95"] = ci
    res["n_test_groups"] = n_g
    res["n_boot"] = n_b
    # open-water subset
    w = np.isin(kt, ["HAB", "nonHAB"])
    res["open_water"] = {
        "n": int(w.sum()),
        "accuracy": float(accuracy_score(y[te][w], scores_test[w] >= thr)),
        "auroc": float(roc_auc_score(y[te][w], scores_test[w])),
        "recall_hab": float((scores_test[w] >= thr)[y[te][w] == 1].mean()),
        "specificity_nonhab": float((scores_test[w] < thr)[y[te][w] == 0].mean()),
    }
    return res


def onnx_scores(session, tiles_u16, indices, bands=slice(0, 11), batch=32):
    """Released small-CNN ONNX: reflectance_dn (B,11,256,256) -> hab_probability."""
    out = []
    idx = np.asarray(indices)
    for s in range(0, len(idx), batch):
        sl = idx[s : s + batch]
        x = np.stack([np.asarray(tiles_u16[i, bands], np.float32) for i in sl])
        p = session.run(["hab_probability"], {"reflectance_dn": x})[0]
        out.append(np.asarray(p).reshape(-1))
    return np.concatenate(out, 0)
