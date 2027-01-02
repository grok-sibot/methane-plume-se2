"""Adelaide 2026 scene fetch, tiling and scoring, matching hab-tile-se2 adelaide-2026/run_scenes.py.

Element84 Earth Search sentinel-2-l2a, PRIMARY input = Earth Search DN + 1000 (raw L2A convention).
Tiling: 10980 px MGRS grid, 256 px tiles, 42x42, last 228 px dropped. Same SCL category rules.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCENES = [
    "S2C_54HTG_20260123_0_L2A",
    "S2C_53HPB_20260123_0_L2A",
    "S2C_53HQB_20260123_0_L2A",
    "S2C_53HPB_20260801_0_L2A",
    "S2C_53HQB_20260801_0_L2A",
    "S2B_53HPB_20261124_0_L2A",
    "S2A_54HTG_20261121_1_L2A",
]
BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
ASSET = {
    "B01": "coastal",
    "B02": "blue",
    "B03": "green",
    "B04": "red",
    "B05": "rededge1",
    "B06": "rededge2",
    "B07": "rededge3",
    "B08": "nir",
    "B8A": "nir08",
    "B11": "swir16",
    "B12": "swir22",
    "SCL": "scl",
}
T = 256
N = 10980
G = N // T
EARTH_SEARCH = "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/{sid}"


def apply_raw_offset(tile_u16):
    """Earth Search harmonised DN -> raw L2A DN: add 1000 to every non-zero spectral value."""
    raw = np.asarray(tile_u16).astype(np.int32)
    raw[:11] = np.where(raw[:11] > 0, raw[:11] + 1000, 0)
    return raw.astype(np.uint16)


def category_from_tile(tile):
    scl = tile[11]
    nod = float(((scl == 0) | (tile[1] == 0)).mean())
    wf = float((scl == 6).mean())
    cf = float(np.isin(scl, [3, 8, 9, 10]).mean())
    lf = float(np.isin(scl, [4, 5, 11]).mean())
    if nod > 0.01:
        cat = "nodata"
    elif cf >= 0.5:
        cat = "cloud"
    elif lf >= 0.5:
        cat = "land"
    elif wf >= 0.5 and cf < 0.1:
        cat = "water"
    else:
        cat = "mixed"
    return cat, wf, cf, lf, nod


def up(a, f, mode):
    import torch

    if f == 1:
        return a
    if mode == "nearest":
        return a.repeat(f, 0).repeat(f, 1)
    t = torch.from_numpy(a.astype(np.float32))[None, None]
    return torch.nn.functional.interpolate(t, scale_factor=f, mode="bilinear", align_corners=False)[0, 0].round().numpy().astype(np.uint16)


def score_raw_tiles(model, tiles, device="cpu", batch=8):
    """tiles: list/array of (12, 256, 256) uint16 in RAW (+1000) convention. Returns HAB probabilities."""
    import torch

    model.eval()
    out = []
    arr = [np.asarray(t, np.float32) for t in tiles]
    with torch.no_grad():
        for s in range(0, len(arr), batch):
            x = torch.from_numpy(np.stack(arr[s : s + batch])).to(device)
            logit = model(x)
            out.append(torch.sigmoid(logit).detach().cpu().numpy().reshape(-1))
    return np.concatenate(out, 0) if out else np.zeros(0, np.float32)


def _get_json(url, retries=6, timeout=60):
    import requests

    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"GET failed after {retries} tries: {url}: {last}")


def fetch_scene_bands(sid, retries=4):
    import rasterio

    item = _get_json(EARTH_SEARCH.format(sid=sid), retries=retries)
    assets = item["assets"]
    full = {}
    crs = tr = None
    for b, k in ASSET.items():
        href = assets[k]["href"]
        last = None
        for attempt in range(retries):
            try:
                with rasterio.open(href) as src:
                    full[b] = src.read(1)
                    if b == "B02":
                        crs, tr = src.crs, src.transform
                last = None
                break
            except Exception as e:
                last = e
                time.sleep(min(30, 2 ** attempt))
        if last is not None:
            raise RuntimeError(f"{sid} band {b} failed: {last}")
    return item, full, crs, tr


def tile_scene(sid, full, crs, tr):
    from rasterio.warp import transform as wtransform

    tiles = []
    meta = []
    nodata_rows = []
    for r in range(G):
        strip = {}
        for b in BANDS + ["SCL"]:
            a = full[b]
            f = N // a.shape[0]
            r0, r1 = r * T // f, -(-(r + 1) * T // f)
            pad = 2 if f > 1 else 0
            lo, hi = max(r0 - pad, 0), min(r1 + pad, a.shape[0])
            u = up(a[lo:hi], f, "nearest" if b == "SCL" else "bilinear")
            off = r * T - lo * f
            strip[b] = u[off : off + T]
        for c in range(G):
            sl = slice(c * T, (c + 1) * T)
            tile = np.stack([strip[b][:, sl] for b in BANDS] + [strip["SCL"][:, sl]])
            cat, wf, cf, lf, nod = category_from_tile(tile)
            x0, y0 = tr * ((c + 0.5) * T, (r + 0.5) * T)
            lon, lat = wtransform(crs, "EPSG:4326", [x0], [y0])
            rec = dict(
                scene=sid,
                row=r,
                col=c,
                lon=lon[0],
                lat=lat[0],
                water_frac=wf,
                cloud_frac=cf,
                land_frac=lf,
                nodata_frac=nod,
                category=cat,
            )
            if cat != "nodata":
                tiles.append(apply_raw_offset(tile))
                meta.append(rec)
            else:
                nodata_rows.append(rec)
    return tiles, meta, nodata_rows


def run_adelaide(model, threshold, out_dir, device="cpu", scenes=None, smoke=False):
    """Score the seven Adelaide scenes. Failed downloads are skipped and reported."""
    from adelaide import coastal_and_persistence

    out_dir = Path(out_dir)
    scene_dir = out_dir / "adelaide_scenes"
    scene_dir.mkdir(parents=True, exist_ok=True)
    scenes = list(scenes or SCENES)
    if smoke:
        scenes = scenes[:1]
    skipped = []
    scored = []
    for sid in scenes:
        try:
            item, full, crs, tr = fetch_scene_bands(sid)
            tiles, meta, nodata_rows = tile_scene(sid, full, crs, tr)
            probs = score_raw_tiles(model, tiles, device=device) if tiles else np.zeros(0)
            rows = list(nodata_rows)
            for rec, p in zip(meta, probs):
                rows.append({**rec, "p_fm_raw": float(p)})
            d = pd.DataFrame(rows).sort_values(["row", "col"])
            d.to_csv(scene_dir / f"{sid}_tiles.csv", index=False)
            info = {
                "id": sid,
                "datetime": item.get("properties", {}).get("datetime"),
                "threshold": float(threshold),
                "n_scored": int(len(tiles)),
                "offset": "Earth Search DN + 1000",
            }
            json.dump(info, open(scene_dir / f"{sid}_info.json", "w"), indent=1)
            scored.append(sid)
            print(sid, d.category.value_counts().to_dict(), flush=True)
            del full
        except Exception as e:
            skipped.append(sid)
            print(f"SKIP {sid}: {type(e).__name__}: {e}", flush=True)
    coastal, jac = (pd.DataFrame(), pd.DataFrame())
    if scored:
        coastal, jac = coastal_and_persistence(scene_dir, "p_fm_raw", threshold, model_name="fm")
        coastal.to_csv(out_dir / "flag_coastal_fraction_fm.csv", index=False)
        jac.to_csv(out_dir / "flag_persistence_across_dates_fm.csv", index=False)
    result = {
        "threshold": float(threshold),
        "scenes_requested": scenes,
        "scenes_scored": scored,
        "skipped_scenes": skipped,
        "coastal": coastal.to_dict(orient="records") if len(coastal) else [],
        "jaccard": jac.to_dict(orient="records") if len(jac) else [],
        "published": {
            "coastal_flag_fraction": "96.5-100%",
            "adelaide_jaccard_23jan_vs_21nov": {"r18ben": 0.695, "small": 0.74},
        },
        "smoke": bool(smoke),
    }
    json.dump(result, open(out_dir / "results_hab_adelaide.json", "w"), indent=1)
    return result
