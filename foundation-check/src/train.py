"""Minimal training loops for the two tasks. Trackio / HF upload stay off unless flagged."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from models import n_params, n_trainable


def dice_bce(logits, y):
    logits = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor(3.0, device=y.device))
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    den = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (den + 1)
    return bce + dice.mean()


def train_methane(model, cache, meta, device, out_dir, *, epochs=8, lr=1e-4, bs=2, seed=0, max_steps=None, log=print):
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model.to(device)
    tr = np.where(meta.split == "train")[0]
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=1e-4)
    hist = []
    for ep in range(1, epochs + 1):
        model.train()
        rng = np.random.default_rng(seed + ep)
        order = rng.permutation(tr)
        losses = []
        t0 = time.time()
        steps = 0
        for s in range(0, len(order), bs):
            idx = np.sort(order[s : s + bs])
            a = torch.from_numpy(np.asarray(cache[idx, :19], np.float32)).to(device)
            y = (a[:, 0:1] >= 0.5).float()
            logits = model(a)
            loss = dice_bce(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
            steps += 1
            if max_steps is not None and steps >= max_steps:
                break
        rec = dict(epoch=ep, train_loss=float(np.mean(losses) if losses else np.nan), epoch_s=time.time() - t0)
        hist.append(rec)
        log(f"[methane] ep {ep}/{epochs} loss {rec['train_loss']:.4f} ({rec['epoch_s']:.0f}s)")
    path = os.path.join(out_dir, "final.pt")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)
    json.dump(dict(history=hist, params=n_params(model), trainable=n_trainable(model)), open(os.path.join(out_dir, "history.json"), "w"), indent=1)
    return path


def train_hab(model, tiles, split_df, device, out_dir, *, epochs=8, lr=1e-4, bs=8, seed=0, max_steps=None, log=print):
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model.to(device)
    y = split_df.tile_is_hab.astype(int).values
    tr = np.where(split_df.split == "train")[0]
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=1e-4)
    lossf = torch.nn.BCEWithLogitsLoss()
    hist = []
    for ep in range(1, epochs + 1):
        model.train()
        rng = np.random.default_rng(seed + ep)
        order = rng.permutation(tr)
        losses = []
        t0 = time.time()
        steps = 0
        for s in range(0, len(order), bs):
            idx = order[s : s + bs]
            x = torch.from_numpy(np.stack([np.asarray(tiles[i], np.float32) for i in idx])).to(device)
            t = torch.from_numpy(y[idx].astype(np.float32)).to(device)
            logit = model(x)
            loss = lossf(logit, t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
            steps += 1
            if max_steps is not None and steps >= max_steps:
                break
        rec = dict(epoch=ep, train_loss=float(np.mean(losses) if losses else np.nan), epoch_s=time.time() - t0)
        hist.append(rec)
        log(f"[hab] ep {ep}/{epochs} loss {rec['train_loss']:.4f} ({rec['epoch_s']:.0f}s)")
    path = os.path.join(out_dir, "final.pt")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)
    json.dump(dict(history=hist, params=n_params(model), trainable=n_trainable(model)), open(os.path.join(out_dir, "history.json"), "w"), indent=1)
    return path
