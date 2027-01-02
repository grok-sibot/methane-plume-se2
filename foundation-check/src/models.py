"""TerraTorch foundation-model wrappers for methane segmentation and HAB classification.

Verified on TerraTorch 1.2.17:
- Prithvi-EO-2.0 300M accepts num_frames=2 and input (B, 6, 2, H, W).
- Two-frame tokens need ReshapeTokensToImage(effective_time_dim=2).
- TerraMind v1 base classification uses IdentityDecoder + AggregateTokens.
- LoRA via EncoderDecoderFactory peft_config works (r=16).

Band mismatches are handled in bands.py and documented in the README.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bands import PRITHVI_HLS_NAMES, PRITHVI_MEAN, PRITHVI_STD, hab_to_terramind_s2l2a

LORA_CFG = dict(
    method="LORA",
    replace_qkv="qkv",
    peft_config_kwargs=dict(
        target_modules=["qkv.q_linear", "qkv.v_linear", "mlp.fc1", "mlp.fc2"],
        lora_alpha=16,
        r=16,
    ),
)


def n_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def n_trainable(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _unwrap(y):
    if hasattr(y, "output"):
        return y.output
    if isinstance(y, (list, tuple)):
        return y[0]
    return y


class TinySeg(nn.Module):
    """CPU smoke stand-in: cache (B,19,H,W) -> logits (B,1,H,W). Not a foundation model."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(19, 8, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(8, 1, 1))

    def forward(self, x):
        return self.net(x.float())


class TinyCls(nn.Module):
    def __init__(self, cin=12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, 8, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(8, 1),
        )

    def forward(self, x):
        return self.net(x.float()).squeeze(1)


class MethanePrithvi(nn.Module):
    """Cache chip (B, >=13, 200, 200) -> plume logits (B, 1, 200, 200).

    Frame 0 = target B2,B3,B4,B8A,B11,B12; frame 1 = bg0 same six bands.
    Input is reflect-padded from 200 to 224 and the logits are cropped back.
    HLS mean/std are applied. MethaneSET is L1C TOA, not HLS surface reflectance.
    """

    def __init__(self, core, img_size=224):
        super().__init__()
        self.core = core
        self.img_size = img_size
        self.register_buffer("mean", torch.tensor(PRITHVI_MEAN).view(1, 6, 1, 1, 1))
        self.register_buffer("std", torch.tensor(PRITHVI_STD).view(1, 6, 1, 1, 1))

    def forward(self, x):
        x = x.float()
        if x.dim() == 4 and x.shape[1] >= 13:
            frames = torch.stack([x[:, 1:7], x[:, 7:13]], dim=2)
        elif x.dim() == 5:
            frames = x
        else:
            raise ValueError(f"unexpected methane input {tuple(x.shape)}")
        frames = (frames - self.mean) / self.std
        _, _, _, h, w = frames.shape
        pad_h, pad_w = max(self.img_size - h, 0), max(self.img_size - w, 0)
        if pad_h or pad_w:
            # 5D (B, C, T, H, W): pad W, H, then T
            frames = F.pad(frames, (0, pad_w, 0, pad_h, 0, 0), mode="reflect")
        logits = _unwrap(self.core(frames))
        if logits.dim() == 4 and logits.shape[1] > 1:
            logits = logits[:, 1:2] - logits[:, 0:1]
        if logits.shape[-2:] != frames.shape[-2:]:
            logits = F.interpolate(logits, size=frames.shape[-2:], mode="bilinear", align_corners=False)
        return logits[:, :, :h, :w]


class HabTerraMind(nn.Module):
    """AMFITRITE tile (B, 12, 256, 256) uint16/float DN -> HAB logit (B,)."""

    def __init__(self, core, b09_fill="zero"):
        super().__init__()
        self.core = core
        self.b09_fill = b09_fill

    def forward(self, tiles):
        arr = tiles.detach().cpu().numpy() if torch.is_tensor(tiles) else np.asarray(tiles)
        xs = [hab_to_terramind_s2l2a(arr[i], b09_fill=self.b09_fill) for i in range(arr.shape[0])]
        x = torch.from_numpy(np.stack(xs)).to(device=tiles.device if torch.is_tensor(tiles) else "cpu")
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        out = _unwrap(self.core(x))
        if out.dim() == 2 and out.shape[1] == 2:
            return out[:, 1] - out[:, 0]
        return out.reshape(out.shape[0], -1)[:, 0]


def build_methane_prithvi(pretrained=True, lora=True, num_frames=2, img_size=224):
    from terratorch.models import EncoderDecoderFactory

    factory = EncoderDecoderFactory()
    kwargs = dict(
        task="segmentation",
        backbone="prithvi_eo_v2_300",
        backbone_kwargs=dict(
            pretrained=pretrained,
            bands=list(PRITHVI_HLS_NAMES),
            num_frames=num_frames,
            img_size=img_size,
        ),
        necks=[
            {"name": "SelectIndices", "indices": [-1]},
            {"name": "ReshapeTokensToImage", "effective_time_dim": num_frames},
        ],
        decoder="FCNDecoder",
        decoder_kwargs=dict(channels=128),
        num_classes=2,
    )
    if lora:
        kwargs["peft_config"] = LORA_CFG
    core = factory.build_model(**kwargs)
    wrap = MethanePrithvi(core, img_size=img_size)
    wrap.used_lora = bool(lora)
    wrap.num_frames = num_frames
    return wrap


def build_hab_terramind(pretrained=True, lora=True, b09_fill="zero"):
    from terratorch.models import EncoderDecoderFactory

    factory = EncoderDecoderFactory()
    kwargs = dict(
        task="classification",
        backbone="terramind_v1_base",
        backbone_kwargs=dict(pretrained=pretrained, modalities=["S2L2A"]),
        necks=[
            {"name": "SelectIndices", "indices": [-1]},
            {"name": "AggregateTokens", "pooling": "mean"},
        ],
        decoder="IdentityDecoder",
        num_classes=2,
    )
    if lora:
        kwargs["peft_config"] = LORA_CFG
    core = factory.build_model(**kwargs)
    wrap = HabTerraMind(core, b09_fill=b09_fill)
    wrap.used_lora = bool(lora)
    return wrap


def verify_prithvi_two_frame(device="cpu", pretrained=False):
    """Build Prithvi with num_frames=2 and run a dummy 200x200 forward."""
    findings = {"num_frames_requested": 2, "ok": False, "pretrained": pretrained}
    try:
        m = build_methane_prithvi(pretrained=pretrained, lora=False, num_frames=2)
        m.to(device).eval()
        x = torch.zeros(1, 19, 200, 200, device=device)
        x[:, 1:13] = 0.1
        with torch.no_grad():
            y = m(x)
        findings.update(ok=True, output_shape=list(y.shape), params=n_params(m), trainable=n_trainable(m))
        if list(y.shape) != [1, 1, 200, 200]:
            findings["ok"] = False
            findings["error"] = f"unexpected output shape {list(y.shape)}"
    except Exception as e:
        findings["error"] = f"{type(e).__name__}: {e}"
    return findings
