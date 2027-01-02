# Foundation-model sanity check

This folder asks whether a large Earth-observation foundation model, fine-tuned on **exactly the same data, splits and metrics**, changes the conclusions of the two small SE-2 models:

1. Methane plume segmentation (`fr_neg` in this repo).
2. HAB tile classification ([hab-tile-se2](https://github.com/grok-sibot/hab-tile-se2)).

`src/hab_split.csv` is the committed location-grouped split from that repo (CC BY 4.0). Credit: Konstantinos Pikounis, AMFITRITE project, dAIEDGE project.

Nothing here replaces the released models. The root `README.md`, `MODEL_CARD.md`, `docs/` and `fullres/` are unchanged. No weights are published.

## Choices

| Task | Foundation model | Tuning | Why |
|---|---|---|---|
| Methane | Prithvi-EO-2.0 300M (`prithvi_eo_v2_300`) | LoRA r=16, α=16 on Q/V and MLP | HLS six bands match MethaneSET B2, B3, B4, B8A, B11, B12. Multi-temporal input is real: TerraTorch 1.2.17 accepts `num_frames=2` and `(B, 6, 2, H, W)`. |
| HAB | TerraMind-1.0-base (`terramind_v1_base`) | LoRA r=16 | TerraMind takes Sentinel-2 L2A. AMFITRITE is L2A with 11 spectral bands. |

LoRA is the default because a May 2026 study ([arXiv 2605.04989](https://arxiv.org/abs/2605.04989)) found it generalised best to new regions, and because a 300M full fine-tune is a poor fit for a T4.

### Band handling

**Methane.** Frame 0 is the target six bands; frame 1 is the `bg0` reference six bands. That is more reference information than `fr_neg`, which sees only reference B11 and B12. Chips are 200×200; Prithvi runs at 224 after reflect pad, then logits are cropped back. Inputs are MethaneSET L1C TOA (DN/10000). Prithvi was pretrained on HLS surface reflectance. HLS mean/std are applied anyway; the TOA vs HLS gap is a documented mismatch, not corrected.

**HAB.** AMFITRITE bands B01–B08, B8A, B11, B12 map onto TerraMind S2L2A. **B09 (water vapour) is missing** and is filled with 0 DN (`B09_FILL=zero`). SCL is unused. Tiles are resized from 256 to 224. The +1000 L2A offset convention of the HAB repo is kept: training uses stored DN; Adelaide Earth Search scenes still need +1000 added, as in the original case study.

## How results will be compared

The rule is in [`preregistered/reading.md`](preregistered/reading.md), written before any foundation-model score.

- Methane is materially better only if unseen-site hit rate at 5 % real FA improves by ≥ 0.10 over `fr_neg` (published 0.402). Scene score = max of `avg_pool2d(sigmoid(logits), 2)`.
- HAB is materially better if test AUROC beats the ResNet-18 by ≥ 0.03 with non-overlapping CIs, or clear-water FPR halves.
- Separately: does the methane unseen-site IoU gap persist, and does the Adelaide coastal-flag pattern persist?

Eval code reuses `colab/methane_fullres.py`, `colab/synplume.py` (scene scores, `thr_at_fa`) and the HAB repo's metric definitions (val balanced-accuracy threshold, location-group bootstrap). CPU tests require the new path to reproduce `fr_neg` test IoU 0.521 / 0.543 / 0.435 and the small CNN accuracy 0.863 from the released ONNX files.

## How to run

This cloud check ran on CPU only. Training needs a GPU.

```bash
# notebooks (generated)
python foundation-check/notebooks/make_nb.py

# CPU tests (needs the caches and released ONNX files; see tests/test_parity.py env vars)
python -m pytest foundation-check/tests -q

# rebuild reports from results JSON only
python foundation-check/make_report.py --methane results_methane.json --out-dir .
```

On Colab, open `notebooks/methane_foundation_colab.ipynb` or `notebooks/hab_foundation_colab.ipynb`. Set `SMOKE_TEST = True` for a tiny dry run. `UPLOAD` and `SYNC_TRACKIO` default to False. `HF_TOKEN` is read from Colab secrets and never printed. Optional upload goes only to the private repo `sighmon/se2-foundation-check-runs`. The notebooks refuse to touch `sighmon/methane-fullres-runs`.

### Time / VRAM (estimates, not measured on Colab)

| | T4 16 GB | A100 40 GB |
|---|---|---|
| Methane LoRA, 8 epochs | ~1.5–3 h, batch 2 | ~25–50 min |
| HAB LoRA, 8 epochs | ~20–40 min | ~8–15 min |

Jetson Orin NX latency is **not measured**.

CPU latency measured on this check's x86 VM (4 vCPU, PyTorch eager, batch 1, LoRA wrapped, **random init**, not pretrained weights): Prithvi-EO-2.0 300M two-frame methane forward ≈ 1034 ms; TerraMind-base HAB forward ≈ 127 ms. These are not Jetson numbers and not ONNX Runtime numbers.

## Layout

- `src/` band mapping, eval wrappers, TerraTorch builders, training, report
- `tests/` band mapping, metric definitions, ONNX parity, smoke
- `notebooks/` generator and the two Colab notebooks
- `preregistered/reading.md` comparison rule
