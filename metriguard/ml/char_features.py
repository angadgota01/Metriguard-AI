"""Character glyph normalization and feature extraction.

Shared identically by training (``metriguard.ml.train``) and inference
(``metriguard.ml.char_ocr``) so there is zero train/serve skew.
"""

from __future__ import annotations

import cv2
import numpy as np

#: Fixed patch size for legacy MLP character classification.
PATCH_SIZE = 24
#: Fixed patch size for PyTorch CNN character classification.
CNN_PATCH_SIZE = 32

#: Supported character vocabulary (printable ASCII + Indian Rupee symbol).
CHAR_VOCAB: tuple[str, ...] = tuple(
    list("0123456789")
    + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    + list("abcdefghijklmnopqrstuvwxyz")
    + list(".,:/()-+%&@'\"#₹|!?")
)

FEATURE_DIM = PATCH_SIZE * PATCH_SIZE + PATCH_SIZE * 2 + 2


def _normalize_glyph_square(glyph_mask: np.ndarray, size: int) -> tuple[np.ndarray, float, float]:
    """Square-pad preserving aspect ratio and return (normalized_patch, aspect, fill)."""
    h, w = glyph_mask.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((size, size), dtype=np.float32), 0.0, 0.0

    side = max(h, w)
    pad_top = (side - h) // 2 + 2
    pad_bottom = side - h - (side - h) // 2 + 2
    pad_left = (side - w) // 2 + 2
    pad_right = side - w - (side - w) // 2 + 2

    squared = cv2.copyMakeBorder(
        glyph_mask,
        pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT,
        value=0,
    )
    resized = cv2.resize(
        squared, (size, size), interpolation=cv2.INTER_AREA
    )
    norm = resized.astype(np.float32) / 255.0
    aspect = float(np.clip(np.log((w + 1.0) / (h + 1.0)), -3.0, 3.0))
    fill = float(np.count_nonzero(glyph_mask) / max(1, h * w))
    return norm, aspect, fill


def extract_char_features(glyph_mask: np.ndarray) -> np.ndarray:
    """Extract a 626-d feature vector from a single character foreground mask.

    Parameters
    ----------
    glyph_mask:
        2D uint8 array where foreground ink is > 0 and background is 0.
    """
    norm, aspect, fill = _normalize_glyph_square(glyph_mask, PATCH_SIZE)
    if norm.max() == 0.0:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    h_proj = norm.mean(axis=1)  # 24 floats
    v_proj = norm.mean(axis=0)  # 24 floats

    return np.concatenate([
        norm.ravel(),
        h_proj,
        v_proj,
        np.array([aspect, fill], dtype=np.float32),
    ])


def extract_batch_features(glyph_masks: list[np.ndarray]) -> np.ndarray:
    """Vectorized batch feature extraction for a list of glyph masks."""
    if not glyph_masks:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)
    return np.vstack([extract_char_features(m) for m in glyph_masks])


def extract_cnn_batch(
    glyph_masks: list[np.ndarray],
    size: int = CNN_PATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(N, 1, size, size)`` glyph patches and ``(N, 2)`` geometric priors."""
    n = len(glyph_masks)
    if n == 0:
        return (
            np.zeros((0, 1, size, size), dtype=np.float32),
            np.zeros((0, 2), dtype=np.float32),
        )
    patches = np.empty((n, 1, size, size), dtype=np.float32)
    geom = np.empty((n, 2), dtype=np.float32)
    for i, mask in enumerate(glyph_masks):
        norm, aspect, fill = _normalize_glyph_square(mask, size)
        patches[i, 0] = norm
        geom[i, 0] = aspect
        geom[i, 1] = fill
    return patches, geom
