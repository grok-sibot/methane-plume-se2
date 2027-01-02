"""Band mapping between the released SE-2 contracts and the foundation-model inputs.

MethaneSET / fr_neg (L1C TOA, DN/10000, 10 m, 200x200):
    cache: 0 mask, 1-6 target B2,B3,B4,B8A,B11,B12, 7-12 bg0 same six bands
    fr_neg input: target six + reference B11,B12  (8 channels)

Prithvi-EO-2.0 HLS six: Blue, Green, Red, Narrow NIR, SWIR1, SWIR2
    = Sentinel-2 B2, B3, B4, B8A, B11, B12  (same order as the methane cache)

HAB AMFITRITE (L2A DN, 256x256): B01,B02,B03,B04,B05,B06,B07,B08,B8A,B11,B12 + SCL
TerraMind S2L2A twelve: those eleven plus B09 (water vapour). B09 is absent from AMFITRITE.
"""
from __future__ import annotations

import numpy as np

# MethaneSET 13-band L1C stack, 0-based (same as colab/methane_fullres.BANDS0)
METHANE_L1C_IDX = [1, 2, 3, 8, 11, 12]  # B2, B3, B4, B8A, B11, B12
METHANE_BAND_NAMES = ["B2", "B3", "B4", "B8A", "B11", "B12"]
PRITHVI_HLS_NAMES = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]
PRITHVI_TO_METHANE = dict(zip(PRITHVI_HLS_NAMES, METHANE_BAND_NAMES))

# Prithvi-EO-2.0 HLS reflectance mean/std (model card / TerraTorch defaults), 0-1 reflectance.
PRITHVI_MEAN = np.array([0.033349, 0.057012, 0.058897, 0.232324, 0.197285, 0.119449], np.float32)
PRITHVI_STD = np.array([0.022691, 0.026807, 0.040041, 0.077917, 0.087087, 0.072419], np.float32)

HAB_CACHE_BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12", "SCL"]
HAB_SMALL_BANDS = HAB_CACHE_BANDS[:11]
TERRAMIND_S2L2A = [
    "COASTAL_AEROSOL", "BLUE", "GREEN", "RED",
    "RED_EDGE_1", "RED_EDGE_2", "RED_EDGE_3",
    "NIR_BROAD", "NIR_NARROW", "WATER_VAPOR", "SWIR_1", "SWIR_2",
]
# AMFITRITE -> TerraMind S2L2A. B09 / WATER_VAPOR has no source band.
HAB_TO_TERRAMIND = {
    "B01": "COASTAL_AEROSOL", "B02": "BLUE", "B03": "GREEN", "B04": "RED",
    "B05": "RED_EDGE_1", "B06": "RED_EDGE_2", "B07": "RED_EDGE_3",
    "B08": "NIR_BROAD", "B8A": "NIR_NARROW", "B11": "SWIR_1", "B12": "SWIR_2",
}
TERRAMIND_B09_INDEX = TERRAMIND_S2L2A.index("WATER_VAPOR")  # 9

# TerraMind S2L2A pretraining stats are in DN (0-10000 scale) in the TerraMind card.
# We keep AMFITRITE DN and let TerraTorch standardize when the backbone supports it.
# Fallback mean/std used only if the backbone does not standardize (documented).
TERRAMIND_S2L2A_MEAN = np.array(
    [752.4, 884.3, 1144.2, 1297.5, 1624.9, 2194.6, 2422.1, 2517.8, 2581.6, 2645.2, 2368.3, 1805.1],
    np.float32,
)
TERRAMIND_S2L2A_STD = np.array(
    [1108.0, 1155.1, 1183.6, 1368.1, 1370.3, 1355.6, 1416.5, 1474.8, 1439.3, 1582.3, 1455.5, 1343.5],
    np.float32,
)


def methane_pair_8ch(cache_chip: np.ndarray) -> np.ndarray:
    """fr_neg contract from a 19- or 31-channel cache chip: target 6 + bg0 B11,B12."""
    t = cache_chip[1:7]
    r = cache_chip[11:13]  # bg0 B11, B12 (cache 7-12 = bg0 six bands)
    return np.concatenate([t, r], 0).astype(np.float32)


def methane_two_frame(cache_chip: np.ndarray) -> np.ndarray:
    """Target and reference as two time frames of the six Prithvi bands. Shape (6, 2, H, W)."""
    target = cache_chip[1:7].astype(np.float32)
    reference = cache_chip[7:13].astype(np.float32)
    return np.stack([target, reference], axis=1)


def prithvi_standardize(x: np.ndarray) -> np.ndarray:
    """x: (6, H, W), (B, 6, H, W) or (B, 6, T, H, W) reflectance in 0-1. HLS stats.
    L1C TOA is a documented mismatch."""
    x = np.asarray(x, np.float32)
    if x.ndim == 3:
        mean, std = PRITHVI_MEAN[:, None, None], PRITHVI_STD[:, None, None]
    elif x.ndim == 4:
        mean, std = PRITHVI_MEAN[None, :, None, None], PRITHVI_STD[None, :, None, None]
    elif x.ndim == 5:
        mean, std = PRITHVI_MEAN[None, :, None, None, None], PRITHVI_STD[None, :, None, None, None]
    else:
        raise ValueError(x.shape)
    return (x - mean) / std


def hab_to_terramind_s2l2a(tile_u16: np.ndarray, b09_fill: str = "zero") -> np.ndarray:
    """tile_u16: (12, H, W) AMFITRITE cache (11 bands + SCL), DN.

    Returns (12, H, W) float32 DN in TerraMind S2L2A order. B09 is missing from AMFITRITE:
    `zero` fills 0 DN; `interp` fills the mean of B8A and B11 as a crude stand-in.
    SCL is dropped. Documented band mismatch.
    """
    if tile_u16.shape[0] < 11:
        raise ValueError(f"expected at least 11 spectral bands, got {tile_u16.shape}")
    spec = tile_u16[:11].astype(np.float32)
    out = np.zeros((12,) + spec.shape[1:], np.float32)
    # AMFITRITE 0-8 = B01-B08,B8A -> TerraMind 0-8; AMFITRITE 9-10 = B11,B12 -> TerraMind 10-11
    out[0:9] = spec[0:9]
    if b09_fill == "zero":
        out[9] = 0.0
    elif b09_fill == "interp":
        out[9] = 0.5 * (spec[8] + spec[9])
    else:
        raise ValueError(b09_fill)
    out[10] = spec[9]
    out[11] = spec[10]
    return out


def pad_to(x, size=224, mode="reflect"):
    """Pad a (..., H, W) array or tensor on the bottom/right to `size`. Returns pad amounts."""
    h, w = int(x.shape[-2]), int(x.shape[-1])
    ph, pw = max(size - h, 0), max(size - w, 0)
    return ph, pw
