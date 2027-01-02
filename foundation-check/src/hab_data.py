"""AMFITRITE download and tile cache. Same layout as hab-tile-se2: (N,12,256,256) uint16."""
from __future__ import annotations

import os
import pathlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12", "SCL"]
HF_DS = "kostaspic/amfitrite-open-waters-hab-sentinel2"


def download_tiles(out_dir, workers=32, limit=None):
    import threading
    import time

    import requests
    from huggingface_hub import HfApi

    from hf_auth import read_hf_token

    root = pathlib.Path(out_dir)
    files = [
        s
        for s in HfApi().list_repo_files(HF_DS, repo_type="dataset")
        if s == "amfitrite_open_waters_master.csv" or (s.startswith("data/") and s.split("/")[-1].split("_")[0] in BANDS)
    ]
    if limit is not None:
        # keep master csv + files for the first `limit` folders listed in split order if split is available
        folders = []
        for s in files:
            if s.startswith("data/"):
                folders.append(s.split("/")[1])
        keep = set(list(dict.fromkeys(folders))[:limit])
        files = [s for s in files if s == "amfitrite_open_waters_master.csv" or (s.startswith("data/") and s.split("/")[1] in keep)]
    todo = [f for f in files if not (root / f).exists()]
    print(len(files), "wanted", len(todo), "to fetch", flush=True)
    headers = {}
    tok = read_hf_token()
    if tok:
        headers["Authorization"] = "Bearer " + tok
    sess = threading.local()
    done = [0]
    lock = threading.Lock()
    failed = []

    def get(f):
        s = getattr(sess, "s", None)
        if s is None:
            s = sess.s = requests.Session()
        url = f"https://huggingface.co/datasets/{HF_DS}/resolve/main/{f}"
        for attempt in range(8):
            try:
                r = s.get(url, headers=headers, timeout=60)
                if r.status_code == 429:
                    time.sleep(30)
                    continue
                r.raise_for_status()
                p = root / f
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.rename(p)
                with lock:
                    done[0] += 1
                    if done[0] % 1000 == 0:
                        print(done[0], time.strftime("%H:%M:%S"), flush=True)
                return
            except Exception:
                time.sleep(5)
        failed.append(f)
        print("FAILED", f, flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(get, todo))
    print("DONE failed:", len(failed), flush=True)
    return failed


def build_cache(data_dir, split_csv, cache_path):
    import tifffile

    d = pd.read_csv(split_csv)
    n = len(d)
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    mm = np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.uint16, shape=(n, len(BANDS), 256, 256))
    bad = []

    def load(i):
        f = pathlib.Path(data_dir) / "data" / d.folder[i]
        for b, name in enumerate(BANDS):
            a = tifffile.imread(f / f"{name}_raw.tif")
            if a.shape != (256, 256):
                bad.append((i, name, a.shape))
                a = np.resize(a, (256, 256))
            mm[i, b] = a

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(load, range(n)))
    mm.flush()
    print("bad shapes", bad[:10], len(bad))
    return cache_path
