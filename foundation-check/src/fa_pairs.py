"""real2024_strict plume-free pairs, same construction as colab/make_syn_r2_nb.py."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from paths import COLAB, FC

for p in (COLAB, FC, os.getcwd()):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import synplume as sp  # noqa: E402

PSUB = "methaneset-s2-pretraining"
REPO = "tacofoundation/methaneset"


def unseen_sites(l0_finetune, seen_map):
    te = l0_finetune[l0_finetune.split == "test"]
    return set(te.loc[~te.id.map(seen_map).fillna(False), "site:location_name"])


def load_pretrain_catalog(data_dir):
    from huggingface_hub import hf_hub_download

    pf = {
        f: hf_hub_download(REPO, f"{PSUB}/.tacocat/{f}", repo_type="dataset", local_dir=data_dir)
        for f in ["level0.parquet", "level1.parquet"]
    }
    p0 = pd.read_parquet(pf["level0.parquet"]).reset_index(drop=True)
    p1 = pd.read_parquet(pf["level1.parquet"], columns=["id", "internal:offset", "internal:size", "internal:source_file", "internal:relative_path"])
    return p0, sp.leaf_index(p1)


def select_fa_rows(p0, l0_finetune, unseen, fa_n=None):
    """Same leak control as round 2: 2024 pairs at sites in neither fine-tune train nor pretraining train."""
    ptr_all = p0[p0.split == "train"]
    pte = p0[p0.split == "test"]
    trained = set(l0_finetune[l0_finetune.split == "train"]["site:location_name"]) | set(ptr_all["site:location_name"])
    strict = pte[~pte["site:location_name"].isin(trained)]
    extra_u = pte[pte["site:location_name"].isin(unseen) & ~pte.index.isin(strict.index)]
    if fa_n:
        k = min(fa_n, len(strict) + len(extra_u))
        ns = max(1, int(round(k * len(strict) / max(len(strict) + len(extra_u), 1))))
        strict = pd.concat(
            [
                strict[strict["site:location_name"].isin(unseen)].head(max(1, ns // 2)),
                strict[~strict["site:location_name"].isin(unseen)].head(max(1, ns - max(1, ns // 2))),
            ]
        )
        extra_u = extra_u.head(max(1, k - ns))
    rows = pd.concat([strict.assign(_strict=True), extra_u.assign(_strict=False)]).reset_index(drop=True)
    rows["_unseen"] = rows["site:location_name"].isin(unseen)
    return rows


def build_fa_cache(rows, leaf_index, data_dir, out_npy, workers=32):
    """12-channel cache: target six bands + reference six bands, DN/10000, float16.

    synplume.build_pair_cache stores only reference B11/B12 (the fr_neg contract).
    The foundation model uses the full six-band reference as a second time frame.
    """
    import threading
    import time

    reader = sp.LeafReader(local_dirs=[data_dir, os.path.join(data_dir, PSUB)])
    n = len(rows)
    if os.path.exists(out_npy):
        bad_p = out_npy + ".bad.npy"
        return np.load(out_npy, mmap_mode="r"), (np.load(bad_p) if os.path.exists(bad_p) else np.zeros(n, bool))
    X = np.lib.format.open_memmap(out_npy + ".tmp", "w+", np.float16, (n, 12, 200, 200))
    bad = np.zeros(n, bool)
    ids = [str(v) for v in rows["id"].values]
    lock = threading.Lock()
    done = [0]

    def work(i):
        try:
            to, ts, tf = leaf_index[(ids[i], "target")]
            ro, rs, rf = leaf_index[(ids[i], "reference")]
            a = sp.decode(reader.read(PSUB, tf, to, ts), sp.BANDS0)
            b = sp.decode(reader.read(PSUB, rf, ro, rs), sp.BANDS0)
            X[i] = np.concatenate([a, b]) / 10000.0
        except Exception as e:
            bad[i] = True
            print("  bad pair", i, type(e).__name__, str(e)[:120])
        with lock:
            done[0] += 1
            if done[0] % 200 == 0:
                print(f"  fa12 {done[0]}/{n}", flush=True)

    from concurrent.futures import ThreadPoolExecutor

    t = time.time()
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, range(n)))
    X.flush()
    del X
    np.save(out_npy + ".bad.npy", bad)
    os.replace(out_npy + ".tmp", out_npy)
    print(f"  fa12 cache done in {time.time() - t:.0f}s, {int(bad.sum())} bad")
    return np.load(out_npy, mmap_mode="r"), bad
