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
