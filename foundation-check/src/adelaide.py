"""Adelaide coastal fraction and date-to-date Jaccard, matching hab-tile-se2 adelaide-2026/persistence.py.

The published script reads scenes/*_tiles.csv with columns p_r18ben_raw / p_small_raw.
This helper accepts a generic probability column so a foundation-model run can use the same
coastal and Jaccard definitions. Existing published CSVs can be re-scored for parity.
"""
from __future__ import annotations

import glob
import itertools
from pathlib import Path

import numpy as np
import pandas as pd


def coastal_and_persistence(scene_dir, prob_col, threshold, model_name="fm"):
    scene_dir = Path(scene_dir)
    files = sorted(glob.glob(str(scene_dir / "*_tiles.csv")))
    D = {Path(f).name[:24]: pd.read_csv(f) for f in files}
    coastal_rows, jac_rows = [], []
    for sid, d in D.items():
        if prob_col not in d.columns:
            raise KeyError(f"{sid} has no column {prob_col}")
        g = d.set_index(["row", "col"])
        land = np.zeros((42, 42), bool)
        for (r, c), t in g.iterrows():
            land[r, c] = t.land_frac > 0.02 or t.water_frac < 0.98
        near = np.zeros_like(land)
        for dr, dc in itertools.product([-1, 0, 1], repeat=2):
            near |= np.roll(np.roll(land, dr, 0), dc, 1)
        w = d[d.category == "water"]
        f = w[w[prob_col] >= threshold]
        nc = np.array([near[r, c] for r, c in zip(f.row, f.col)]) if len(f) else np.array([], bool)
        allc = np.array([near[r, c] for r, c in zip(w.row, w.col)]) if len(w) else np.array([], bool)
        coastal_rows.append(
            dict(
                scene=sid,
                model=model_name,
                water_tiles=len(w),
                flagged=len(f),
                flagged_coastal=int(nc.sum()) if len(f) else 0,
                frac_flagged_coastal=round(float(nc.mean()), 3) if len(f) else np.nan,
                frac_all_water_coastal=round(float(allc.mean()), 3) if len(w) else np.nan,
            )
        )
    for a, b in itertools.combinations(D, 2):
        if a[4:9] != b[4:9]:
            continue
        fa = set(map(tuple, D[a][(D[a].category == "water") & (D[a][prob_col] >= threshold)][["row", "col"]].values))
        fb = set(map(tuple, D[b][(D[b].category == "water") & (D[b][prob_col] >= threshold)][["row", "col"]].values))
        jac_rows.append(
            dict(
                a=a,
                b=b,
                model=model_name,
                n_a=len(fa),
                n_b=len(fb),
                both=len(fa & fb),
                jaccard=round(len(fa & fb) / max(len(fa | fb), 1), 3),
            )
        )
    return pd.DataFrame(coastal_rows), pd.DataFrame(jac_rows)


def published_parity(hab_repo):
    """Recompute coastal fraction and Jaccard from the published Adelaide CSVs."""
    hab_repo = Path(hab_repo)
    pub_c = pd.read_csv(hab_repo / "adelaide-2026" / "flag_coastal_fraction.csv")
    pub_j = pd.read_csv(hab_repo / "adelaide-2026" / "flag_persistence_across_dates.csv")
    # thresholds from published eval json
    import json

    out = {}
    for key, col, eval_name in [
        ("r18ben", "p_r18ben_raw", "r18ben_nomask_d2"),
        ("small", "p_small_raw", "small_nomask_d2"),
    ]:
        thr = json.load(open(hab_repo / "results" / f"eval_{eval_name}.json"))["threshold_from_val"]
        c, j = coastal_and_persistence(hab_repo / "adelaide-2026" / "scenes", col, thr, model_name=key)
        out[key] = {"coastal": c, "jaccard": j, "thr": thr}
        # compare to published
        pc = pub_c[pub_c.model == key].reset_index(drop=True)
        pj = pub_j[pub_j.model == key].reset_index(drop=True)
        if not np.allclose(c.frac_flagged_coastal.fillna(-1), pc.frac_flagged_coastal.fillna(-1), atol=1e-9):
            raise AssertionError(f"coastal fraction mismatch for {key}")
        if list(j.jaccard) != list(pj.jaccard):
            raise AssertionError(f"jaccard mismatch for {key}: {list(j.jaccard)} vs {list(pj.jaccard)}")
    return out
