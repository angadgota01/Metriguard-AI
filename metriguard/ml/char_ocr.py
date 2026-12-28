"""Custom self-made ML OCR engine (CV line/character segmenter + trained PyTorch CNN).

Uses a custom Convolutional Neural Network (``CharOCRCNN``) trained from
scratch on synthetic multi-font & augmented glyph patches.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np

from .char_features import CNN_PATCH_SIZE, extract_cnn_batch

logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).resolve().parent / "models" / "char_ocr_cnn.pt"
ENGINE_CUSTOM_ML = "CustomML-OCR (PyTorch CNN)"


def build_char_cnn(num_classes: int):
    """Construct the PyTorch 2D Convolutional Neural Network for glyph OCR."""
    import torch
    import torch.nn as nn

    class CharOCRCNN(nn.Module):
        def __init__(self, n_classes: int) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),  # 32 -> 16

                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),  # 16 -> 8

                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((2, 2)),
            )
            self.head = nn.Sequential(
                nn.Linear(128 * 2 * 2 + 2, 192),
                nn.BatchNorm1d(192),
                nn.ReLU(inplace=True),
                nn.Dropout(0.20),
                nn.Linear(192, n_classes),
            )

        def forward(self, x: torch.Tensor, geom: torch.Tensor) -> torch.Tensor:
            feat = self.features(x).flatten(1)
            return self.head(torch.cat([feat, geom], dim=1))

    return CharOCRCNN(num_classes)


def _find_polarity_boxes(
    gray: np.ndarray,
    binary_mask: np.ndarray,
    expect_dark_fg: bool,
) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Extract valid glyph-sized connected components with polarity verification."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    img_h, img_w = gray.shape[:2]
    comps: list[tuple[int, int, int, int, np.ndarray]] = []

    for i in range(1, num_labels):
        x, y, w, h, area = (
            int(stats[i, cv2.CC_STAT_LEFT]),
            int(stats[i, cv2.CC_STAT_TOP]),
            int(stats[i, cv2.CC_STAT_WIDTH]),
            int(stats[i, cv2.CC_STAT_HEIGHT]),
            int(stats[i, cv2.CC_STAT_AREA]),
        )
        # Filter noise, huge borders, and horizontal separator lines.
        # Allow small punctuation (h >= 2, area >= 3); orphan filtering happens
        # during line grouping so periods/commas stay attached to their line.
        if h < 2 or h > 140 or w < 2 or w > 180 or area < 3:
            continue
        if w > 5.0 * h and h <= 6:
            continue
        if x == 0 and y == 0 and w > 0.8 * img_w:
            continue

        comp_mask = (labels[y : y + h, x : x + w] == i).astype(np.uint8) * 255

        # Verify actual intensity polarity against a 3px local border.
        bx1, by1 = max(0, x - 3), max(0, y - 3)
        bx2, by2 = min(img_w, x + w + 3), min(img_h, y + h + 3)
        patch_gray = gray[by1:by2, bx1:bx2]
        full_fg = np.zeros_like(patch_gray, dtype=bool)
        full_fg[y - by1 : y - by1 + h, x - bx1 : x - bx1 + w] = comp_mask > 0
        bg_pixels = patch_gray[~full_fg]
        fg_pixels = patch_gray[full_fg]
        if fg_pixels.size == 0 or bg_pixels.size == 0:
            continue

        fg_mean = float(fg_pixels.mean())
        bg_mean = float(bg_pixels.mean())
        if expect_dark_fg and fg_mean >= bg_mean - 6.0:
            continue
        if not expect_dark_fg and fg_mean <= bg_mean + 6.0:
            continue

        comps.append((x, y, w, h, comp_mask))

    return comps


def _group_into_lines(
    comps: list[tuple[int, int, int, int, np.ndarray]],
) -> list[list[tuple[int, int, int, int, np.ndarray]]]:
    """Cluster components into horizontal text lines/phrases."""
    if not comps:
        return []

    # Primary components (h >= 8) establish text rows; small punctuation/dots
    # attach to the nearest existing row so they never form orphan lines.
    primary = [c for c in comps if c[3] >= 8]
    secondary = [c for c in comps if c[3] < 8]
    if not primary:
        return []

    sorted_comps = sorted(primary, key=lambda c: c[1] + c[3] / 2.0)
    rows: list[list[tuple[int, int, int, int, np.ndarray]]] = []
    row_centers: list[float] = []
    row_heights: list[float] = []

    for comp in sorted_comps:
        x, y, w, h, _ = comp
        cy = y + h / 2.0
        best_idx = -1
        best_dist = 1e9
        for idx, (rcy, rh) in enumerate(zip(row_centers, row_heights)):
            dist = abs(cy - rcy)
            if dist <= max(6.0, 0.58 * max(h, rh)) and dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx >= 0:
            rows[best_idx].append(comp)
            n = len(rows[best_idx])
            row_centers[best_idx] = (
                sum(c[1] + c[3] / 2.0 for c in rows[best_idx]) / n
            )
            row_heights[best_idx] = float(
                np.median([c[3] for c in rows[best_idx]])
            )
        else:
            rows.append([comp])
            row_centers.append(cy)
            row_heights.append(float(h))

    # Attach small punctuation (periods, commas, colons, i-dots) to their row.
    row_spans = [
        (min(c[1] for c in r), max(c[1] + c[3] for c in r)) for r in rows
    ]
    for comp in secondary:
        x, y, w, h, _ = comp
        cy = y + h / 2.0
        best_idx = -1
        best_dist = 1e9
        for idx, ((ry1, ry2), rh) in enumerate(zip(row_spans, row_heights)):
            if ry1 - 5 <= cy <= ry2 + 5:
                dist = abs(cy - (ry1 + ry2) / 2.0)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
        if best_idx >= 0:
            rows[best_idx].append(comp)

    # Split each row into phrase segments where horizontal gap is large
    # (e.g., two-column tables in e-commerce listings).
    phrases: list[list[tuple[int, int, int, int, np.ndarray]]] = []
    for row in rows:
        row.sort(key=lambda c: c[0])
        med_h = float(np.median([c[3] for c in row]))
        gap_thresh = max(24.0, 2.0 * med_h)

        current: list[tuple[int, int, int, int, np.ndarray]] = [row[0]]
        cur_right = row[0][0] + row[0][2]
        for comp in row[1:]:
            if comp[0] - cur_right > gap_thresh:
                phrases.append(current)
                current = [comp]
            else:
                current.append(comp)
            cur_right = max(cur_right, comp[0] + comp[2])
        if current:
            phrases.append(current)

    return phrases


def _merge_vertical_parts(
    phrase: list[tuple[int, int, int, int, np.ndarray]],
) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Merge vertically stacked parts of one glyph (i, j, :, ;, =, %, ")."""
    if len(phrase) <= 1:
        return phrase

    phrase = sorted(phrase, key=lambda c: c[0])
    merged: list[tuple[int, int, int, int, np.ndarray]] = []
    used = [False] * len(phrase)

    for i in range(len(phrase)):
        if used[i]:
            continue
        x1, y1, w1, h1, m1 = phrase[i]
        group = [(x1, y1, w1, h1, m1)]
        used[i] = True

        gx1, gy1, gx2, gy2 = x1, y1, x1 + w1, y1 + h1
        for j in range(i + 1, len(phrase)):
            if used[j]:
                continue
            x2, y2, w2, h2, m2 = phrase[j]
            if x2 > gx2 + 2:
                break
            # Never merge a horizontal dash/hyphen with an adjacent glyph.
            if (h1 <= 4 and w1 >= 2 * h1) or (h2 <= 4 and w2 >= 2 * h2):
                continue
            overlap = min(gx2, x2 + w2) - max(gx1, x2)
            min_w = min(gx2 - gx1, w2)
            # Only merge vertically separated parts (e.g. dot over 'i', colon ':')
            # that share significant horizontal overlap.
            vert_separated = (y2 >= gy2 - 2) or (gy1 >= y2 + h2 - 2)
            if min_w > 0 and overlap >= 0.55 * min_w and vert_separated:
                group.append((x2, y2, w2, h2, m2))
                used[j] = True
                gx1 = min(gx1, x2)
                gy1 = min(gy1, y2)
                gx2 = max(gx2, x2 + w2)
                gy2 = max(gy2, y2 + h2)

        if len(group) == 1:
            merged.append(group[0])
        else:
            canvas = np.zeros((gy2 - gy1, gx2 - gx1), dtype=np.uint8)
            for cx, cy, cw, ch, cm in group:
                canvas[cy - gy1 : cy - gy1 + ch, cx - gx1 : cx - gx1 + cw] = (
                    np.maximum(
                        canvas[cy - gy1 : cy - gy1 + ch, cx - gx1 : cx - gx1 + cw],
                        cm,
                    )
                )
            merged.append((gx1, gy1, gx2 - gx1, gy2 - gy1, canvas))

    return merged


def _split_wide_glyphs(
    glyphs: list[tuple[int, int, int, int, np.ndarray]],
    med_h: float,
    depth: int = 0,
) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Split touching characters at vertical projection minima."""
    if depth >= 2:
        return glyphs
    out: list[tuple[int, int, int, int, np.ndarray]] = []
    for x, y, w, h, mask in glyphs:
        split_wide = w > max(14.0, 1.38 * med_h) and w > 1.35 * h
        split_dash = w >= 10 and h >= 10
        if split_wide or split_dash:
            col_sum = (mask > 0).sum(axis=0).astype(np.float32)
            lo = max(2, int(0.22 * w))
            hi = min(w - 2, int(0.78 * w))
            if hi > lo:
                split_rel = lo + int(np.argmin(col_sum[lo:hi]))
                peak = float(col_sum.max()) if col_sum.size else 0.0
                left_h = int(np.count_nonzero(mask[:, :split_rel].any(axis=1)))
                is_dash_touch = split_dash and col_sum[split_rel] <= 2.0 and left_h <= 0.45 * h
                is_wide_valley = split_wide and peak > 0 and col_sum[split_rel] <= 0.15 * peak
                if is_wide_valley or is_dash_touch:
                    left_m = mask[:, :split_rel]
                    right_m = mask[:, split_rel:]
                    sub = []
                    for sx, sm in ((x, left_m), (x + split_rel, right_m)):
                        ys, xs = np.where(sm > 0)
                        if ys.size >= 4:
                            y0, y1 = int(ys.min()), int(ys.max()) + 1
                            x0, x1 = int(xs.min()), int(xs.max()) + 1
                            sub.append((sx + x0, y + y0, x1 - x0, y1 - y0, sm[y0:y1, x0:x1]))
                    if len(sub) == 2:
                        out.extend(_split_wide_glyphs(sub, med_h, depth + 1))
                        continue
        out.append((x, y, w, h, mask))
    return out


class CustomMlOcrEngine:
    """Custom-trained PyTorch CNN character recognition + CV line segmentation."""

    name = ENGINE_CUSTOM_ML

    def __init__(self, model_path: Path | None = None) -> None:
        self._backend = "cnn"
        self._torch_model = None
        self._patch_size = CNN_PATCH_SIZE

        cnn_path = model_path or MODEL_PATH
        if not cnn_path.exists():
            raise RuntimeError(
                f"Custom PyTorch CNN OCR model not found at {cnn_path}. "
                "Run `python -m metriguard.ml.train` to train it."
            )
        try:
            import torch

            ckpt = torch.load(cnn_path, map_location="cpu", weights_only=False)
            classes = list(ckpt["classes"])
            self._patch_size = int(ckpt.get("patch_size", CNN_PATCH_SIZE))
            model = build_char_cnn(len(classes))
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self._torch_model = model
            self._classes = np.asarray(classes)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load PyTorch CNN OCR model at {cnn_path}: {exc}"
            ) from exc

    def _predict_probs(self, masks: list[np.ndarray]) -> np.ndarray:
        import torch

        patches, geom = extract_cnn_batch(masks, size=self._patch_size)
        with torch.no_grad():
            logits = self._torch_model(
                torch.from_numpy(patches),
                torch.from_numpy(geom),
            )
            return torch.softmax(logits, dim=1).cpu().numpy()

    def recognize_crop(self, crop_bgr: np.ndarray, min_confidence: float = 0.0) -> tuple[str, float]:
        """Recognize text inside an already-localized line crop."""
        out = self.run(crop_bgr, min_confidence=min_confidence)
        if not out.boxes:
            return "", 0.0
        text = " ".join(b.text for b in out.boxes).strip()
        conf = float(np.mean([b.confidence for b in out.boxes]))
        return text, round(conf, 4)

    def has_rupee_symbol(self, crop_bgr: np.ndarray, min_prob: float = 0.70) -> bool:
        """Return True if our trained PyTorch CNN detects a '₹' glyph in ``crop_bgr``."""
        if crop_bgr is None or crop_bgr.size == 0:
            return False
        matches = np.where(self._classes == "₹")[0]
        if matches.size == 0:
            return False
        rupee_idx = int(matches[0])
        for rotated in (crop_bgr, cv2.rotate(crop_bgr, cv2.ROTATE_180)):
            gray = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY) if rotated.ndim == 3 else rotated
            m_dark = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 14
            )
            m_light = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -12
            )
            comps = _find_polarity_boxes(gray, m_dark, True) + _find_polarity_boxes(gray, m_light, False)
            # Only consider character-sized components (avoid tiny noise dots).
            masks = [c[4] for c in comps if c[3] >= 8 and c[2] >= 4]
            if not masks:
                continue
            probs = self._predict_probs(masks)
            if float(probs[:, rupee_idx].max()) >= min_prob:
                return True
        return False

    def run(self, image_bgr: np.ndarray, min_confidence: float = 0.0):
        from ..perception.ocr_engine import OcrBox, OcrOutput

        started = time.perf_counter()
        if image_bgr is None or image_bgr.size == 0:
            return OcrOutput(engine=self.name, elapsed_ms=0)

        gray = (
            cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            if image_bgr.ndim == 3
            else image_bgr
        )
        if float(gray.std()) < 2.0:
            return OcrOutput(
                boxes=[],
                engine=self.name,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )

        mask_dark = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 31, 14,
        )
        mask_light = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, -12,
        )

        comps_dark = _find_polarity_boxes(gray, mask_dark, expect_dark_fg=True)
        comps_light = _find_polarity_boxes(gray, mask_light, expect_dark_fg=False)

        phrases = _group_into_lines(comps_dark) + _group_into_lines(comps_light)
        if not phrases:
            return OcrOutput(
                boxes=[],
                engine=self.name,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )

        # Prepare all character masks across all phrases for one batch inference.
        phrase_meta: list[tuple[tuple[int, int, int, int], float, list[tuple[int, int, int, int]]]] = []
        all_masks: list[np.ndarray] = []

        for phrase in phrases:
            merged = _merge_vertical_parts(phrase)
            med_h = float(np.median([c[3] for c in merged]))
            glyphs = _split_wide_glyphs(merged, med_h)
            if not glyphs:
                continue

            x1 = min(g[0] for g in glyphs)
            y1 = min(g[1] for g in glyphs)
            x2 = max(g[0] + g[2] for g in glyphs)
            y2 = max(g[1] + g[3] for g in glyphs)
            char_h = float(np.percentile([g[3] for g in glyphs], 75))

            glyph_boxes: list[tuple[int, int, int, int]] = []
            for gx, gy, gw, gh, gm in glyphs:
                glyph_boxes.append((gx, gy, gx + gw, gy + gh))
                all_masks.append(gm)
            phrase_meta.append(((x1, y1, x2, y2), char_h, glyph_boxes))

        if not all_masks:
            return OcrOutput(
                boxes=[],
                engine=self.name,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )

        probs = self._predict_probs(all_masks)
        pred_indices = probs.argmax(axis=1)
        pred_confs = probs[np.arange(len(pred_indices)), pred_indices]
        pred_chars = self._classes[pred_indices]

        boxes: list[OcrBox] = []
        offset = 0
        for (bx1, by1, bx2, by2), char_h, glyph_boxes in phrase_meta:
            n = len(glyph_boxes)
            chars = pred_chars[offset : offset + n]
            confs = pred_confs[offset : offset + n]
            offset += n

            # Filter out isolated tiny noise boxes (<= 2 chars and small height).
            if n <= 2 and (char_h < 12.0 or bx2 - bx1 < 12):
                continue
            # Reconstruct text with spaces where horizontal gap exceeds threshold,
            # and disambiguate vertical-bar / case confusions using word context.
            parts: list[str] = []
            space_thresh = max(4.0, char_h * 0.40)
            line_cy = (by1 + by2) / 2.0
            for k in range(n):
                if k > 0:
                    gap = glyph_boxes[k][0] - glyph_boxes[k - 1][2]
                    if gap > space_thresh:
                        parts.append(" ")
                ch = str(chars[k])
                gw = glyph_boxes[k][2] - glyph_boxes[k][0]
                gh = glyph_boxes[k][3] - glyph_boxes[k][1]
                gcy = (glyph_boxes[k][1] + glyph_boxes[k][3]) / 2.0
                prev_ch = parts[-1] if parts else " "
                if gh <= 4 and (gw >= 2 * gh or abs(gcy - line_cy) <= 0.22 * char_h):
                    if prev_ch == "-":
                        continue
                    ch = "-"
                elif ch in ("I", "|") and prev_ch.islower():
                    ch = "l"
                elif ch == "D" and (prev_ch.islower() or gh <= 0.80 * char_h):
                    ch = "o"
                elif ch == "O" and (prev_ch.islower() or gh <= 0.80 * char_h):
                    ch = "o"
                elif ch in ("X", "S", "C", "U", "W", "V", "Z") and (prev_ch.islower() or gh <= 0.80 * char_h):
                    ch = ch.lower()
                parts.append(ch)

            text = "".join(parts).strip()
            confidence = float(np.mean(confs)) if len(confs) else 0.0
            if not text or confidence < min_confidence:
                continue
            alnum_count = sum(ch.isalnum() for ch in text)
            if (alnum_count < 2 and char_h < 20.0) or (alnum_count < 3 and char_h < 15.0):
                continue

            polygon = [
                [float(bx1), float(by1)],
                [float(bx2), float(by1)],
                [float(bx2), float(by2)],
                [float(bx1), float(by2)],
            ]
            boxes.append(
                OcrBox(
                    text=text,
                    confidence=round(confidence, 4),
                    polygon=polygon,
                    bbox=(bx1, by1, bx2, by2),
                    char_height_px=round(char_h, 2),
                    line_index=0,
                )
            )

        boxes.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
        for idx, box in enumerate(boxes):
            box.line_index = idx

        elapsed = int((time.perf_counter() - started) * 1000)
        return OcrOutput(boxes=boxes, engine=self.name, elapsed_ms=elapsed)
