"""Generate the two Colab notebooks from this folder's Python sources.

    python notebooks/make_nb.py
writes methane_foundation_colab.ipynb and hab_foundation_colab.ipynb next to this file.
"""
from __future__ import annotations

import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
REPO_COLAB = os.path.join(HERE, "..", "..", "colab")


def _read(path):
    with open(path) as f:
        return f.read()


def notebook(cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    return nb


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n"))


def writefile_cell(name, text):
    return code(f"%%writefile {name}\n{text}")


METHANE_MD = r'''
# Foundation-model check: methane plume segmentation (Colab)

Sanity check of the released `fr_neg` methane model by LoRA fine-tuning **Prithvi-EO-2.0 300M** on the same MethaneSET `methaneset-s2-finetune` split, then scoring with the same 20 m IoU and scene-score definitions.

**Pre-registered bar:** materially better only if unseen-site hit rate at 5 % real FA improves by **≥ 0.10** over `fr_neg` (published 0.402). See `preregistered/reading.md`.

**Not a replacement for the released SE-2 model.** Nothing is published. `UPLOAD` and `SYNC_TRACKIO` default to False. Checkpoint upload, if enabled, goes only to the private repo `sighmon/se2-foundation-check-runs`. This notebook never touches `sighmon/methane-fullres-runs`.

**How to run:** Runtime → GPU (T4 or A100). Add Colab secret `HF_TOKEN` if you will upload. Then Runtime → Run all. `SMOKE_TEST = True` runs a tiny subset; those numbers mean nothing.

## Time / VRAM estimates (not measured on Colab in this check)

| | T4 16 GB | A100 40 GB |
|---|---|---|
| LoRA Prithvi-300M, 200→224, batch 2–4, AMP | fits; batch 2 likely | batch 4–8 |
| 8 epochs, 2,362 chips | ~1.5–3 h (estimate) | ~25–50 min (estimate) |
| download + 10 m cache | ~15–30 min | ~10–20 min |
| test IoU + 5 % FA hit rate | needs the 8,740 `real2024_strict` pairs | same |

Estimates assume LoRA (≈7 M trainable of ≈311 M). Full fine-tune would need more VRAM and is not the default.
'''

HAB_MD = r'''
# Foundation-model check: HAB tile classification (Colab)

Sanity check of the HAB tile classifiers by LoRA fine-tuning **TerraMind-1.0-base** on the same AMFITRITE tiles and location-grouped `split.csv`.

**Pre-registered bar:** materially better if test AUROC improves by **≥ 0.03** over the ResNet-18 (0.938) with non-overlapping CIs, **or** clear-water FPR halves (0.064 → ≤ 0.032). Adelaide coastal-flag pattern is reported separately.

**How to run:** Runtime → GPU. `SMOKE_TEST = True` for a tiny subset. `UPLOAD` / `SYNC_TRACKIO` default False. Private upload repo only: `sighmon/se2-foundation-check-runs`.

## Time / VRAM estimates (not measured on Colab in this check)

| | T4 16 GB | A100 40 GB |
|---|---|---|
| LoRA TerraMind-base, 224 px, batch 8–16 | fits | fits |
| 8 epochs, 2,037 train tiles | ~20–40 min (estimate) | ~8–15 min (estimate) |
| AMFITRITE download + cache | ~15–40 min | same (network) |
| Adelaide 7 scenes | download + tile + score, ~20–40 min | similar |
'''


def methane_nb():
    cells = [
        md(METHANE_MD),
        md("## 1. Config"),
        code(
            """
SMOKE_TEST = False
UPLOAD = False                 # private repo only
SYNC_TRACKIO = False           # Trackio Space sync stays off (402 PRO required last time)
SAVE_RUNS_PRIVATE = False
PRIVATE_REPO = 'sighmon/se2-foundation-check-runs'
EPOCHS = 8
LR = 1e-4
BATCH = 2
LORA = True
PRETRAINED = True
BOOT_N = 1000
FA_N = None                    # None: all real2024_strict pairs
"""
        ),
        md("## 2. Setup"),
        code(
            """
import os, sys, subprocess, json, time
IN_COLAB = 'google.colab' in sys.modules or os.path.exists('/content')
import importlib.util
need = [m for m in ['terratorch', 'peft', 'onnxruntime', 'rasterio', 'huggingface_hub', 'pyarrow', 'sklearn'] if importlib.util.find_spec(m) is None]
if need:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'terratorch==1.2.17', 'peft>=0.15.0', 'onnxruntime', 'rasterio', 'huggingface_hub', 'pyarrow', 'scikit-learn', 'nbformat'], check=True)
else:
    print('packages already importable')
import numpy as np, pandas as pd, torch
if SMOKE_TEST:
    EPOCHS, BATCH, BOOT_N, FA_N = 1, 2, 20, 8
WORK = '/content/foundation-check-methane' if IN_COLAB else os.path.abspath('foundation-check-methane')
os.makedirs(WORK, exist_ok=True); os.chdir(WORK)
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device', DEV, 'smoke', SMOKE_TEST)
"""
        ),
        md("## 3. Write source modules"),
    ]
    for name in [
        "paths.py",
        "bands.py",
        "hf_auth.py",
        "methane_eval.py",
        "methane_data.py",
        "fa_pairs.py",
        "models.py",
        "train.py",
        "report.py",
    ]:
        cells.append(writefile_cell(name, _read(os.path.join(SRC, name))))
    cells.append(writefile_cell("methane_fullres.py", _read(os.path.join(REPO_COLAB, "methane_fullres.py"))))
    cells.append(writefile_cell("synplume.py", _read(os.path.join(REPO_COLAB, "synplume.py"))))
    cells.append(
        code(
            """
# paths.py expects foundation-check layout; on Colab we run flat. Patch REPO/COLAB to cwd.
import pathlib, paths
paths.FC = pathlib.Path('.').resolve()
paths.REPO = paths.FC
paths.COLAB = paths.FC
paths.PREREG = paths.FC / 'reading.md'
"""
        )
    )
    cells += [
        md("## 4. HF token (Colab secret only; never printed)"),
        code(
            """
from hf_auth import login_if_needed, read_hf_token
need = bool(UPLOAD or SAVE_RUNS_PRIVATE)
ok = login_if_needed(required=need)
print('HF login', 'ok' if ok else 'skipped (public data)')
assert 'HF_TOKEN' not in (read_hf_token() or '')
"""
        ),
        md("## 5. Pre-register the reading"),
        code(
            """
PREREG = '''"""
            + _read(os.path.join(HERE, "..", "preregistered", "reading.md")).replace("'''", "\\'\\'\\'")
            + """'''
open('reading.md','w').write(PREREG)
print(PREREG.splitlines()[0])
"""
        ),
        md("## 6. Data"),
        code(
            """
from methane_data import download_finetune, build_or_load_cache, meta_from_l0
l0, l1, zipdir = download_finetune('data', smoke=SMOKE_TEST)
meta = meta_from_l0(l0, smoke=SMOKE_TEST)
meta.to_csv('data/meta.csv', index=False)
X = build_or_load_cache(l0, l1, zipdir, 'data/cache10m.npy')
print(X.shape, meta.split.value_counts().to_dict())
"""
        ),
        md("## 7. Verify two-frame Prithvi, then train"),
        code(
            """
from models import build_methane_prithvi, verify_prithvi_two_frame, n_params, n_trainable, TinySeg
from train import train_methane
findings = verify_prithvi_two_frame(device='cpu', pretrained=False)
print('two-frame verify', findings)
json.dump(findings, open('two_frame_verify.json','w'), indent=1)
if findings.get('ok'):
    model = build_methane_prithvi(pretrained=PRETRAINED and not SMOKE_TEST, lora=LORA, num_frames=2)
else:
    print('TWO-FRAME BUILD FAILED; falling back is not automatic. See findings.')
    raise SystemExit(findings)
print('params', n_params(model), 'trainable', n_trainable(model), 'lora', getattr(model, 'used_lora', None))
train_methane(model, X, meta, DEV, 'runs/prithvi_lora', epochs=EPOCHS, lr=LR, bs=BATCH, max_steps=3 if SMOKE_TEST else None)
"""
        ),
        md("## 8. Evaluate (same IoU / scene-score definitions)"),
        code(
            """
from methane_eval import (
    accumulate_iou_20m, iou_from_counts, pick_val_threshold, seen_unseen_map,
    scene_score_20m, hit_mask_20m, bootstrap_iou, bootstrap_rate, thr_at_fa,
    chip_iou_rows,
)
import methane_fullres as mf

model.eval()
def predict_split(idx):
    probs, masks = [], []
    idx = np.asarray(idx)
    bs = 2
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            sl = idx[s:s+bs]
            a = torch.from_numpy(np.asarray(X[sl, :19], np.float32)).to(DEV)
            logits = model(a).float().cpu().numpy()
            probs.append(1/(1+np.exp(-logits)))
            masks.append((np.asarray(X[sl, 0:1]) >= 0.5).astype(np.float32))
    return np.concatenate(probs), np.concatenate(masks)

va = np.where(meta.split=='validation')[0]
te = np.where(meta.split=='test')[0]
pv, yv = predict_split(va)
pt, yt = predict_split(te)
val_thr, _ = pick_val_threshold(pv, yv)
l0_full = pd.read_parquet('data/methaneset-s2-finetune/.tacocat/level0.parquet') if os.path.exists('data/methaneset-s2-finetune/.tacocat/level0.parquet') else l0
seen = seen_unseen_map(l0_full)
ids = meta.id.values[te]
subsets = {
    'all': np.ones(len(te), bool),
    'seen': np.array([seen.get(i, False) for i in ids]),
    'unseen': np.array([not seen.get(i, False) for i in ids]),
}
out = {'val_threshold': val_thr, 'smoke': SMOKE_TEST, 'params': n_params(model), 'trainable': n_trainable(model)}
for thr_name, thr in [('05', 0.5), ('val', val_thr)]:
    for name, sel in subsets.items():
        tp, fp, fn = accumulate_iou_20m(pt[sel], yt[sel], thr=thr)
        out[f'iou_{name}_{thr_name}'] = iou_from_counts(tp, fp, fn)
print({k: out[k] for k in out if k.startswith('iou_') or k=='val_threshold'})
json.dump(out, open('results_methane_partial.json','w'), indent=1)
# real plume-free FA pairs (same real2024_strict rule as the synthetic-plume rounds)
from fa_pairs import load_pretrain_catalog, select_fa_rows, build_fa_cache, unseen_sites
from methane_eval import seen_unseen_map as _seen
seen_map = _seen(l0_full)
UNSEEN = unseen_sites(l0_full, seen_map)
p0, P1 = load_pretrain_catalog('data')
FA_ROWS = select_fa_rows(p0, l0_full, UNSEEN, fa_n=FA_N)
XF, bad = build_fa_cache(FA_ROWS, P1, 'data', f'data/pairs_testfa12_{len(FA_ROWS)}.npy', workers=16)
strict = np.where(FA_ROWS._strict.values & ~bad)[0]
neg_scores = []
model.eval()
with torch.no_grad():
    for s in range(0, len(strict), 2):
        sl = strict[s:s+2]
        pair = np.asarray(XF[sl], np.float32)  # 12 ch: target six + reference six
        fake = np.zeros((len(sl), 19, 200, 200), np.float32)
        fake[:, 1:13] = pair
        logits = model(torch.from_numpy(fake).to(DEV)).float().cpu().numpy()
        neg_scores.append(scene_score_20m(1/(1+np.exp(-logits))))
neg = np.concatenate(neg_scores) if neg_scores else np.zeros(0)
thr5 = thr_at_fa(neg, 0.05) if len(neg) else float('nan')
hits = hit_mask_20m(pt, yt)
unseen_sel = subsets['unseen']
out['unseen_hit_5fa'] = float((hits[unseen_sel] >= thr5).mean()) if unseen_sel.any() and len(neg) else float('nan')
out['all_hit_5fa'] = float((hits >= thr5).mean()) if len(neg) else float('nan')
out['fa_threshold_5pct'] = thr5
out['n_fa_strict'] = int(len(strict))
out['note_fa_reference'] = 'FA pairs use the full six-band reference as Prithvi frame 1, matching plume-chip scoring.'
out['measured'] = not SMOKE_TEST
sites = meta['site:location_name'].astype(str).values[te]
seen_flag = subsets['seen']
# per-chip arrays for a later CI recompute; site-grouped bootstrap now
arrays = {'ids': meta.id.values[te], 'sites': sites, 'seen': seen_flag, 'hit_score': hits, 'fa_scene_scores': neg}
for thr_name, thr in [('05', 0.5), ('val', val_thr)]:
    tp, fp, fn = chip_iou_rows(pt, yt, thr=thr)
    arrays[f'tp_{thr_name}'] = tp; arrays[f'fp_{thr_name}'] = fp; arrays[f'fn_{thr_name}'] = fn
    for sub, sel in subsets.items():
        if sel.any():
            out[f'iou_{sub}_{thr_name}_ci'] = bootstrap_iou(tp[sel], fp[sel], fn[sel], sites[sel], n=BOOT_N)
hit_flag = hits >= thr5
for sub, sel in subsets.items():
    if sel.any() and len(neg):
        out[f'{sub}_hit_5fa_ci'] = bootstrap_rate(hit_flag[sel], sites[sel], n=BOOT_N)
np.savez('methane_test_arrays.npz', **{k: np.asarray(v) for k, v in arrays.items()})
ckpt = 'runs/prithvi_lora/final.pt'
out['checkpoint_bytes'] = os.path.getsize(ckpt) if os.path.exists(ckpt) else None
# CPU latency of one chip, measured on this runtime
model_cpu = model.to('cpu').eval()
x1 = torch.from_numpy(np.asarray(X[te[0]:te[0]+1, :19], np.float32))
with torch.no_grad():
    model_cpu(x1)
    t0 = time.time(); model_cpu(x1); out['cpu_ms'] = (time.time() - t0) * 1000
model.to(DEV)
json.dump(out, open('results_methane.json','w'), indent=1)
from report import write_report
write_report({'methane': {'foundation': out, 'fr_neg': {'iou_all_05': 0.521, 'iou_seen_05': 0.543, 'iou_unseen_05': 0.435, 'unseen_hit_5fa': 0.402}},
              'efficiency': {'methane_foundation': {'params': out['params'], 'trainable': out['trainable'], 'bytes': out.get('checkpoint_bytes'), 'cpu_ms': out.get('cpu_ms')}}},
             'report_methane.md', open('reading.md').read())
print(json.dumps({k: out[k] for k in out if 'hit' in k or k.startswith('iou_')}, indent=1))
"""
        ),
        md("## 9. Optional private upload (off by default)"),
        code(
            """
if UPLOAD or SAVE_RUNS_PRIVATE:
    if not PRIVATE_REPO.startswith('sighmon/'):
        raise SystemExit('refusing upload: unexpected repo')
    if PRIVATE_REPO == 'sighmon/methane-fullres-runs':
        raise SystemExit('refusing to touch methane-fullres-runs')
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(PRIVATE_REPO, private=True, exist_ok=True, repo_type='model')
    api.upload_folder(folder_path='runs/prithvi_lora', repo_id=PRIVATE_REPO, path_in_repo='methane_prithvi_lora')
    print('uploaded to private repo', PRIVATE_REPO)
else:
    print('upload skipped')
if SYNC_TRACKIO:
    print('SYNC_TRACKIO is True but this notebook does not sync a public Space.')
"""
        ),
        md("## 10. Files to download"),
        code(
            """
import zipfile
WANTED = ['results_methane.json', 'results_methane_partial.json', 'report_methane.md', 'reading.md',
          'methane_test_arrays.npz', 'two_frame_verify.json', 'runs/prithvi_lora/history.json', 'runs/prithvi_lora/final.pt']
present = [f for f in WANTED if os.path.exists(f)]
print('download these files:')
for f in present: print(' ', f, os.path.getsize(f))
with zipfile.ZipFile('foundation_check_methane_outputs.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in present: z.write(f)
print('zip foundation_check_methane_outputs.zip', os.path.getsize('foundation_check_methane_outputs.zip'))
try:
    from google.colab import files
    files.download('foundation_check_methane_outputs.zip')
except Exception:
    print('not on Colab: zip is in', os.getcwd())
"""
        ),
    ]
    return notebook(cells)


def hab_nb():
    cells = [
        md(HAB_MD),
        md("## 1. Config"),
        code(
            """
SMOKE_TEST = False
UPLOAD = False
SYNC_TRACKIO = False
SAVE_RUNS_PRIVATE = False
PRIVATE_REPO = 'sighmon/se2-foundation-check-runs'
EPOCHS = 8
LR = 1e-4
BATCH = 8
LORA = True
PRETRAINED = True
BOOT_N = 2000
B09_FILL = 'zero'   # AMFITRITE has no B09; documented mismatch
"""
        ),
        md("## 2. Setup"),
        code(
            """
import os, sys, subprocess, json
IN_COLAB = 'google.colab' in sys.modules or os.path.exists('/content')
import importlib.util
need = [m for m in ['terratorch', 'peft', 'onnxruntime', 'huggingface_hub', 'sklearn', 'tifffile'] if importlib.util.find_spec(m) is None]
if need:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'terratorch==1.2.17', 'peft>=0.15.0', 'onnxruntime', 'huggingface_hub', 'scikit-learn', 'tifffile', 'rasterio', 'pyarrow'], check=True)
else:
    print('packages already importable')
import numpy as np, pandas as pd, torch
if SMOKE_TEST:
    EPOCHS, BATCH, BOOT_N = 1, 4, 20
WORK = '/content/foundation-check-hab' if IN_COLAB else os.path.abspath('foundation-check-hab')
os.makedirs(WORK, exist_ok=True); os.chdir(WORK)
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device', DEV, 'smoke', SMOKE_TEST)
"""
        ),
        md("## 3. Write source modules"),
    ]
    for name in ["paths.py", "bands.py", "hf_auth.py", "hab_eval.py", "hab_data.py", "adelaide.py", "adelaide_scenes.py", "models.py", "train.py", "report.py"]:
        cells.append(writefile_cell(name, _read(os.path.join(SRC, name))))
    cells.append(writefile_cell("hab_split.csv", _read(os.path.join(SRC, "hab_split.csv"))))
    cells += [
        md("## 4. HF token (Colab secret only; never printed)"),
        code(
            """
from hf_auth import login_if_needed
ok = login_if_needed(required=bool(UPLOAD or SAVE_RUNS_PRIVATE))
print('HF login', 'ok' if ok else 'skipped')
"""
        ),
        md("## 5. Pre-register the reading"),
        code(
            "open('reading.md','w').write(" + json_repr_placeholder() + ")\nprint('pre-registered reading written')"
        ),
        md("## 6. Data"),
        code(
            """
from hab_data import download_tiles, build_cache
limit = 32 if SMOKE_TEST else None
download_tiles('data', workers=32, limit=limit)
split = pd.read_csv('hab_split.csv')
if SMOKE_TEST:
    # keep tiles whose folders were downloaded
    have = set(os.listdir('data/data')) if os.path.isdir('data/data') else set()
    split = split[split.folder.isin(have)].reset_index(drop=True)
    split.to_csv('hab_split_smoke.csv', index=False)
    split_path = 'hab_split_smoke.csv'
else:
    split_path = 'hab_split.csv'
if not os.path.exists('cache/tiles_u16.npy'):
    os.makedirs('cache', exist_ok=True)
    build_cache('data', split_path, 'cache/tiles_u16.npy')
tiles = np.load('cache/tiles_u16.npy', mmap_mode='r')
split = pd.read_csv(split_path)
print(tiles.shape, split.split.value_counts().to_dict())
"""
        ),
        md("## 7. Train TerraMind LoRA"),
        code(
            """
from models import build_hab_terramind, n_params, n_trainable
from train import train_hab
model = build_hab_terramind(pretrained=PRETRAINED and not SMOKE_TEST, lora=LORA, b09_fill=B09_FILL)
print('params', n_params(model), 'trainable', n_trainable(model), 'lora', model.used_lora)
train_hab(model, tiles, split, DEV, 'runs/terramind_lora', epochs=EPOCHS, lr=LR, bs=BATCH, max_steps=3 if SMOKE_TEST else None)
"""
        ),
        md("## 8. Evaluate with the HAB repo metrics"),
        code(
            """
from hab_eval import pick_threshold, metrics, bootstrap_cis
model.eval()
def scores(idx):
    out=[]
    with torch.no_grad():
        for s in range(0, len(idx), 8):
            sl = idx[s:s+8]
            x = torch.from_numpy(np.stack([np.asarray(tiles[i], np.float32) for i in sl])).to(DEV)
            out.append(torch.sigmoid(model(x)).cpu().numpy())
    return np.concatenate(out)
y = split.tile_is_hab.astype(int).values
va = np.where(split.split=='val')[0]; te = np.where(split.split=='test')[0]
pv, pt = scores(va), scores(te)
thr = pick_threshold(y[va], pv)
res = {'threshold_from_val': thr, 'val': metrics(y[va], pv, split.kind.values[va], thr),
       'test': metrics(y[te], pt, split.kind.values[te], thr), 'smoke': SMOKE_TEST,
       'params': n_params(model), 'trainable': n_trainable(model)}
if not SMOKE_TEST:
    ci, ng, nb = bootstrap_cis(y[te], pt, split.kind.values[te], split.group.values[te], thr, n=BOOT_N)
    res['test_ci95'] = ci; res['n_test_groups'] = ng; res['n_boot'] = nb
res['measured'] = not SMOKE_TEST
ckpt = 'runs/terramind_lora/final.pt'
res['checkpoint_bytes'] = os.path.getsize(ckpt) if os.path.exists(ckpt) else None
model_cpu = model.to('cpu').eval()
x1 = torch.from_numpy(np.asarray(tiles[te[0]:te[0]+1], np.float32))
with torch.no_grad():
    model_cpu(x1)
    t0 = __import__('time').time(); model_cpu(x1); res['cpu_ms'] = (__import__('time').time() - t0) * 1000
model.to(DEV)
json.dump(res, open('results_hab.json','w'), indent=1)
print(json.dumps({k: res[k] for k in ('threshold_from_val','test')}, indent=1))
"""
        ),
        md("## 8b. Adelaide coastal fraction and persistence"),
        code(
            """
import subprocess, pathlib
from adelaide_scenes import run_adelaide, score_raw_tiles, apply_raw_offset
repo = pathlib.Path('hab-tile-se2')
if not repo.exists():
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/grok-sibot/hab-tile-se2.git', str(repo)], check=True)
# CPU scoring-path check on a synthetic RAW tile (always runs)
synth = np.zeros((12, 256, 256), np.uint16); synth[:11] = 200; synth[11] = 6
synth = apply_raw_offset(synth)
p_synth = score_raw_tiles(model.to(DEV), [synth], device=DEV, batch=1)
print('synthetic tile score', float(p_synth[0]))
if SMOKE_TEST:
    adelaide = {'smoke': True, 'scenes_scored': [], 'skipped_scenes': [], 'coastal': [], 'jaccard': [],
                'note': 'smoke: synthetic scoring path ran; full scene download skipped'}
    json.dump(adelaide, open('results_hab_adelaide.json','w'), indent=1)
    print('smoke: skip Adelaide scene download')
else:
    adelaide = run_adelaide(model, thr, '.', device=DEV, smoke=False)
    print('Adelaide scored', adelaide.get('scenes_scored'), 'skipped', adelaide.get('skipped_scenes'))
from report import write_report
write_report({'hab': {'foundation': res,
                      'small': {'test': {'accuracy': 0.863, 'auroc': 0.924, 'recall_hab': 0.821, 'fpr_nonHAB': 0.113}},
                      'r18ben': {'test': {'accuracy': 0.874, 'auroc': 0.938, 'recall_hab': 0.786, 'fpr_nonHAB': 0.064},
                                 'test_ci95': {'auroc': [0.9051647409856908, 0.9623881712926702]}},
                      'adelaide': adelaide},
              'efficiency': {'hab_foundation': {'params': res['params'], 'trainable': res['trainable'],
                                               'bytes': res.get('checkpoint_bytes'), 'cpu_ms': res.get('cpu_ms')}}},
             'report_hab.md', open('reading.md').read())
print('published comparison: flags 96.5-100% coastal; Adelaide Jaccard 0.695 / 0.74')
"""
        ),
        md("## 9. Optional private upload (off by default)"),
        code(
            """
if UPLOAD or SAVE_RUNS_PRIVATE:
    if PRIVATE_REPO == 'sighmon/methane-fullres-runs':
        raise SystemExit('refusing to touch methane-fullres-runs')
    from huggingface_hub import HfApi
    api = HfApi(); api.create_repo(PRIVATE_REPO, private=True, exist_ok=True)
    api.upload_folder(folder_path='runs/terramind_lora', repo_id=PRIVATE_REPO, path_in_repo='hab_terramind_lora')
else:
    print('upload skipped')
"""
        ),
        md("## 10. Files to download"),
        code(
            """
import zipfile
WANTED = ['results_hab.json', 'results_hab_adelaide.json', 'report_hab.md', 'reading.md',
          'flag_coastal_fraction_fm.csv', 'flag_persistence_across_dates_fm.csv',
          'runs/terramind_lora/history.json', 'runs/terramind_lora/final.pt']
present = [f for f in WANTED if os.path.exists(f)]
print('download these files:')
for f in present: print(' ', f, os.path.getsize(f))
with zipfile.ZipFile('foundation_check_hab_outputs.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in present: z.write(f)
print('zip foundation_check_hab_outputs.zip', os.path.getsize('foundation_check_hab_outputs.zip'))
try:
    from google.colab import files
    files.download('foundation_check_hab_outputs.zip')
except Exception:
    print('not on Colab: zip is in', os.getcwd())
"""
        ),
    ]
    return notebook(cells)


def json_repr_placeholder():
    text = _read(os.path.join(HERE, "..", "preregistered", "reading.md"))
    return repr(text)


def main():
    nbf.write(methane_nb(), os.path.join(HERE, "methane_foundation_colab.ipynb"))
    nbf.write(hab_nb(), os.path.join(HERE, "hab_foundation_colab.ipynb"))
    print("wrote notebooks")


if __name__ == "__main__":
    main()
