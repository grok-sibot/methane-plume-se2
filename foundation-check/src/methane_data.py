"""MethaneSET download and 10 m cache, reusing colab/methane_fullres.build_cache."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from paths import COLAB

if str(COLAB) not in sys.path:
    sys.path.insert(0, str(COLAB))
import methane_fullres as mf  # noqa: E402

REPO_DS = "tacofoundation/methaneset"
SUB = "methaneset-s2-finetune"
SMALL_SMOKE = ["Oman", "Poland", "Russian_Federation", "Venezuela", "Argentina", "China", "Jordan"]


def download_finetune(data_dir, smoke=False):
    from huggingface_hub import hf_hub_download

    os.makedirs(data_dir, exist_ok=True)
    meta_files = {}
    for f in ["level0.parquet", "level1.parquet", "COLLECTION.json"]:
        meta_files[f] = hf_hub_download(REPO_DS, f"{SUB}/.tacocat/{f}", repo_type="dataset", local_dir=data_dir)
    l0 = pd.read_parquet(meta_files["level0.parquet"]).reset_index(drop=True)
    l1 = pd.read_parquet(meta_files["level1.parquet"])
    if smoke:
        l0 = l0[l0["internal:source_file"].isin([f"{SUB}_{c}.tacozip" for c in SMALL_SMOKE])].reset_index(drop=True)
    zips = sorted(l0["internal:source_file"].unique())
    zipdir = os.path.join(data_dir, SUB)
    for z in zips:
        hf_hub_download(REPO_DS, f"{SUB}/{z}", repo_type="dataset", local_dir=data_dir)
    return l0, l1, zipdir


def build_or_load_cache(l0, l1, zipdir, cache_path, workers=None):
    if not os.path.exists(cache_path):
        mf.build_cache(l0, l1, zipdir, cache_path, workers=workers)
    return mf.load_cache(cache_path, to_ram="auto")


def meta_from_l0(l0, smoke=False):
    meta = l0[[c for c in mf.META_COLS if c in l0.columns]].copy()
    if smoke:
        meta["split"] = [["train", "train", "validation", "test"][i % 4] for i in range(len(meta))]
    return meta
