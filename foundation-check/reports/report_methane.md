# Foundation-model sanity check

## Pre-registered reading (fixed text, written before results)

# Pre-registered reading (written before any foundation-model result)

This file is the comparison rule for the foundation-model sanity check. It is fixed before training.
Nothing in it is a measured result. Unmeasured quantities stay marked **not measured**.

## Models under test

- Methane baseline: released `fr_neg` (U-Net, MobileNetV2, 4.13 M params). Published test IoU on the 20 m grid at threshold 0.5: all 0.521, seen 0.543, unseen 0.435. Unseen-site hit rate at a matched 5 % real false-alarm rate: 0.402.
- HAB baselines: ResNet-18 BigEarthNet no-mask (test accuracy 0.874, AUROC 0.938, HAB recall 0.786, clear-water FPR 0.064) and small CNN (accuracy 0.863, AUROC 0.924).
- Candidate: one open Earth-observation foundation model per task, fine-tuned on the same data, splits and metrics.

## Materially better

**Methane.** The foundation model is materially better if the unseen-site plume hit rate at a matched 5 % real false-alarm rate improves by **≥ 0.10** over `fr_neg`. That is the same bar the synthetic-plume rounds used. Hit rate uses the identical scene-score definition: `scene_score = max over the 20 m grid of avg_pool2d(sigmoid(logits), 2)`. False alarms are measured on real plume-free scenes (`real2024_strict`). The threshold is the smallest value that keeps the real false-alarm rate at or below 5 % (`synplume.thr_at_fa`).

**HAB.** The foundation model is materially better if **either**:

1. test AUROC improves by **≥ 0.03** over the ResNet-18 BigEarthNet no-mask model **and** the 95 % bootstrap CIs do not overlap, **or**
2. clear-water FPR (FPR on `nonHAB` tiles) **halves** relative to that ResNet-18 (0.064 → ≤ 0.032).

The small CNN is reported side by side; the material-better bar is against the picked ResNet-18.

## Separate questions (not part of the material-better bar)

- **Unseen-site gap (methane).** Does the seen-minus-unseen IoU gap at threshold 0.5 persist? `fr_neg` gap is 0.543 − 0.435 = 0.108. Report the foundation model's gap with bootstrap CIs. "Persists" means the unseen IoU remains lower than seen IoU.
- **Adelaide coastal-flag pattern (HAB).** Do flags stay mostly coastal (the existing coastal-fraction definition) and persist across dates (Jaccard of flagged water tiles on the same MGRS grid)? The published models flagged 96.5–100 % coastal water tiles. Report whether the foundation model shows the same pattern.

## Also reported (not a go/no-go)

- Parameter count, checkpoint / ONNX size, and CPU latency (this machine or Colab CPU). Jetson Orin NX latency is **not measured**.
- Methane IoU all / seen / unseen at threshold 0.5 and at a val-calibrated pixel threshold (the 0.05–0.95 grid value that maximises val 20 m IoU).
- HAB test accuracy, balanced accuracy, AUROC, HAB recall, FPR by class, open-water subset, with the same location-group bootstrap CIs as the HAB repo.

## Honesty rules

- Metrics come from the reused eval code, or from a reimplementation that first reproduces the published baseline numbers.
- Smoke-test numbers are meaningless and are labelled as such.
- No checkpoint is published. Optional upload is private-only and off by default.

## Status

- methane foundation metrics: measured
- HAB foundation metrics: not measured
- Adelaide foundation-model flags: not measured
- Jetson / SE-2 latency: not measured

## Methane

| model | IoU all @0.5 | IoU seen @0.5 | IoU unseen @0.5 | IoU all @val | IoU seen @val | IoU unseen @val | unseen hit @5% real FA | all hit @5% real FA |
|---|---|---|---|---|---|---|---|---|
| fr_neg | 0.521 | 0.543 | 0.435 | not measured | not measured | not measured | 0.402 | not measured |
| foundation | 0.433 | 0.449 | 0.376 | 0.448 | 0.465 | 0.385 | 0.311 | 0.399 |

Foundation bootstrap CIs: not measured

## HAB

| model | accuracy | AUROC | HAB recall | clear-water FPR | AUROC 95% CI |
|---|---|---|---|---|---|
| r18ben | 0.874 | 0.938 | 0.786 | 0.064 | 0.905–0.962 |
| small | 0.863 | 0.924 | 0.821 | 0.113 | not measured |
| foundation | not measured | not measured | not measured | not measured | not measured |

### Adelaide coastal fraction and persistence

Published comparison: flagged water tiles were 96.5–100% coastal; Adelaide 23 Jan vs 21 Nov Jaccard 0.695 (ResNet-18) and 0.74 (small CNN).
Foundation-model Adelaide metrics: not measured

## Size and CPU latency

| model | params | trainable | size | CPU latency |
|---|---|---|---|---|
| methane_foundation | 311228674 | 7342338 | not measured | not measured |

Jetson Orin NX latency: not measured.

## Decision

Methane: NOT materially better. unseen_hit_5fa 0.311 vs fr_neg 0.402 (delta -0.091; bar is delta >= 0.10). Unseen-site IoU gap at 0.5: 0.073 (seen 0.449, unseen 0.376); gap persists.
