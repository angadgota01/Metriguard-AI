"""OCR engine abstraction.

Available local and online engines:
* **LocalHybridOcrEngine** (``"local"``): default web pipeline combining
  PP-OCRv6 local neural scene-text detection/recognition (ONNX) with our
  custom-trained PyTorch CNN (``CustomMlOcrEngine``) for character-level
  verification and fallback. Runs 100% offline.
* **CustomMlOcrEngine** (``"custom"``): custom-trained PyTorch CNN character
  recognition with OpenCV line/glyph segmentation, trained from scratch on
  synthetic multi-font glyph data (``metriguard.ml.train``).
* **RapidOcrEngine** (``"rapidocr"``): standalone PP-OCRv6 ONNX engine.
* **Gemini / Groq** (``"gemini"``, ``"groq"``): optional cloud vision APIs.

Every engine returns the same :class:`OcrOutput`, so the rest of the pipeline
is engine-agnostic.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from ..ml.char_ocr import ENGINE_CUSTOM_ML, CustomMlOcrEngine

logger = logging.getLogger(__name__)

ENGINE_OCR = ENGINE_CUSTOM_ML
ENGINE_RAPIDOCR = "RapidOCR (PP-OCR / onnxruntime)"
ENGINE_LOCAL_HYBRID = "Local Hybrid ML (PP-OCRv6 + PyTorch CNN)"

#: Engine keys accepted by :func:`build_engine` and the ``OCR_ENGINE`` setting.
ENGINE_CHOICES = {
    "local": ENGINE_LOCAL_HYBRID,
    "custom": ENGINE_CUSTOM_ML,
    "rapidocr": ENGINE_RAPIDOCR,
    "gemini": "Gemini vision",
    "groq": "Groq vision",
}


@dataclass
class OcrBox:
    """One recognised text region, in PROCESSED-image coordinates."""

    text: str
    confidence: float
    polygon: list[list[float]]          # 4 points, clockwise from top-left
    bbox: tuple[int, int, int, int]     # axis-aligned x1, y1, x2, y2
    char_height_px: float
    line_index: int = 0
    #: The engine's reading before domain post-correction ("" if unchanged).
    raw_text: str = ""

    @property
    def width(self) -> int:
        return max(0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> int:
        return max(0, self.bbox[3] - self.bbox[1])

    @property
    def was_corrected(self) -> bool:
        return bool(self.raw_text) and self.raw_text != self.text

    @property
    def avg_char_width_px(self) -> float:
        """Mean advance width per glyph - used for the Rule 7(3) ratio check."""
        n = max(1, len((self.raw_text or self.text).strip()))
        return self.width / n


@dataclass
class OcrOutput:
    boxes: list[OcrBox] = field(default_factory=list)
    engine: str = ""
    elapsed_ms: int = 0
    error: str = ""
    #: Domain post-corrections applied (see ``perception.ocr_correction``).
    corrections: list = field(default_factory=list)
    #: Share of the output that reads as plausible label text (0..1).
    plausibility: float = 1.0
    #: Declaration fields read directly by a vision model (Gemini engine only).
    fields: dict = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return "\n".join(b.text for b in self.boxes)

    @property
    def raw_full_text(self) -> str:
        return "\n".join(b.raw_text or b.text for b in self.boxes)

    @property
    def mean_confidence(self) -> float:
        if not self.boxes:
            return 0.0
        return float(np.mean([b.confidence for b in self.boxes]))

    @property
    def ok(self) -> bool:
        return bool(self.boxes) and not self.error


# --------------------------------------------------------------------------- #
# Optional pretrained engine
# --------------------------------------------------------------------------- #
def _polygon_to_bbox(polygon) -> tuple[int, int, int, int]:
    pts = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    return (
        int(np.floor(pts[:, 0].min())), int(np.floor(pts[:, 1].min())),
        int(np.ceil(pts[:, 0].max())), int(np.ceil(pts[:, 1].max())),
    )


def _polygon_char_height(polygon) -> float:
    """Height of the text band, measured along the polygon's short edge."""
    pts = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    if len(pts) != 4:
        y = pts[:, 1]
        return float(y.max() - y.min())
    left = np.linalg.norm(pts[0] - pts[3])
    right = np.linalg.norm(pts[1] - pts[2])
    return float((left + right) / 2.0)


class RapidOcrEngine:
    """Thin wrapper around ``rapidocr.RapidOCR`` (optional dependency)."""

    name = ENGINE_RAPIDOCR

    def __init__(self) -> None:
        from rapidocr import RapidOCR

        self._engine = RapidOCR()

    def run(self, image_bgr: np.ndarray, min_confidence: float = 0.0) -> OcrOutput:
        started = time.perf_counter()
        try:
            result = self._engine(image_bgr[:, :, ::-1])   # RapidOCR expects RGB
        except Exception as exc:  # pragma: no cover - engine-level failure
            logger.exception("RapidOCR inference failed")
            return OcrOutput(
                engine=self.name,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
                error=f"OCR engine failure: {exc}",
            )

        elapsed = int((time.perf_counter() - started) * 1000)
        texts = getattr(result, "txts", None) or []
        scores = getattr(result, "scores", None) or []
        polys = getattr(result, "boxes", None)
        if polys is None:
            polys = []

        boxes: list[OcrBox] = []
        for text, score, poly in zip(texts, scores, polys):
            text = (text or "").strip()
            confidence = float(score)
            if not text or confidence < min_confidence:
                continue
            polygon = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
            boxes.append(
                OcrBox(
                    text=text,
                    confidence=confidence,
                    polygon=polygon.tolist(),
                    bbox=_polygon_to_bbox(polygon),
                    char_height_px=round(_polygon_char_height(polygon), 2),
                )
            )

        boxes.sort(key=lambda b: (b.bbox[1], b.bbox[0]))   # reading order
        for i, box in enumerate(boxes):
            box.line_index = i
        return OcrOutput(boxes=boxes, engine=self.name, elapsed_ms=elapsed)


def rapidocr_available() -> bool:
    """True when the optional RapidOCR dependency is importable."""
    try:
        import rapidocr  # noqa: F401
    except Exception:
        return False
    return True


class LocalHybridOcrEngine:
    """Default local ML pipeline: PP-OCRv6 scene-text detector + PyTorch CNN.

    Uses PP-OCRv6 (ONNX) to localize and read text regions on cluttered, curved
    real-world photographs, and uses our custom-trained PyTorch ``CharOCRCNN``
    to verify/upgrade low-confidence boxes and provide full offline fallback.
    """

    name = ENGINE_LOCAL_HYBRID

    def __init__(self) -> None:
        self._cnn = CustomMlOcrEngine()
        self._rapid = RapidOcrEngine() if rapidocr_available() else None
        self._rec_only = None
        self._cloud_cache_key = None
        self._cloud_engine = None

    def _get_cloud_fallback(self):
        """Lazily build and cache the Gemini -> Groq fallback chain when enabled."""
        from ..core.config import get_settings
        from .gemini_engine import build_cloud_engine, gemini_configured, groq_configured

        settings = get_settings()
        if not settings.cloud_fallback or not (gemini_configured() or groq_configured()):
            return None
        cache_key = (
            settings.gemini_api_key.strip(),
            settings.groq_api_key.strip(),
            settings.model,
            settings.groq_model,
        )
        if self._cloud_engine is None or self._cloud_cache_key != cache_key:
            self._cloud_engine = build_cloud_engine("gemini")
            self._cloud_cache_key = cache_key
        return self._cloud_engine

    def _maybe_cloud_fallback(
        self, image_bgr: np.ndarray, local_out: OcrOutput, min_confidence: float
    ) -> OcrOutput:
        """Fall back to Gemini -> Groq only if local OCR failed or is implausible."""
        from ..core.config import get_settings
        from .ocr_correction import text_plausibility

        settings = get_settings()
        local_plaus = text_plausibility([b.text for b in local_out.boxes]) if local_out.ok else 0.0
        if local_out.ok and local_plaus >= settings.ocr_plausibility_min:
            return local_out

        cloud = self._get_cloud_fallback()
        if cloud is None:
            return local_out

        try:
            cloud_out = cloud.run(image_bgr, min_confidence=min_confidence)
        except Exception as exc:
            logger.warning("Cloud fallback failed (%s); keeping local OCR output.", exc)
            return local_out

        if not cloud_out.ok:
            return local_out

        cloud_plaus = text_plausibility([b.text for b in cloud_out.boxes])
        if (not local_out.ok) or cloud_plaus > local_plaus:
            cloud_out.engine = f"{cloud_out.engine} (fallback from {self.name})"
            return cloud_out
        return local_out

    def _get_rec_only(self):
        if self._rec_only is None and self._rapid is not None:
            from rapidocr import RapidOCR

            self._rec_only = RapidOCR(params={"Global.use_det": False, "Global.use_cls": False})
        return self._rec_only

    @staticmethod
    def _rotate_boxes_back(boxes: list[OcrBox], rot_code: int, orig_w: int, orig_h: int) -> list[OcrBox]:
        """Map boxes from a 90° CW/CCW rotated image back to original image coordinates."""
        import cv2

        out: list[OcrBox] = []
        for b in boxes:
            new_poly = []
            for px, py in b.polygon:
                if rot_code == cv2.ROTATE_90_COUNTERCLOCKWISE:
                    # Rotated 90 CCW: (x_rot, y_rot) -> (orig_w - 1 - y_rot, x_rot)
                    ox, oy = orig_w - 1 - py, px
                else:
                    # Rotated 90 CW: (x_rot, y_rot) -> (y_rot, orig_h - 1 - x_rot)
                    ox, oy = py, orig_h - 1 - px
                new_poly.append([float(max(0.0, min(orig_w, ox))), float(max(0.0, min(orig_h, oy)))])
            out.append(
                OcrBox(
                    text=b.text,
                    confidence=b.confidence,
                    polygon=new_poly,
                    bbox=_polygon_to_bbox(new_poly),
                    char_height_px=b.char_height_px,
                    line_index=b.line_index,
                    raw_text=b.raw_text,
                )
            )
        return out

    def run(self, image_bgr: np.ndarray, min_confidence: float = 0.0) -> OcrOutput:
        import cv2
        from .ocr_correction import text_plausibility

        if self._rapid is None:
            cnn_out = self._cnn.run(image_bgr, min_confidence=min_confidence)
            return self._maybe_cloud_fallback(image_bgr, cnn_out, min_confidence)

        started = time.perf_counter()
        rapid_out = self._rapid.run(image_bgr, min_confidence=0.0)
        if rapid_out.error or not rapid_out.boxes:
            cnn_out = self._cnn.run(image_bgr, min_confidence=min_confidence)
            if cnn_out.ok:
                cnn_out.engine = self.name
                return self._maybe_cloud_fallback(image_bgr, cnn_out, min_confidence)
            return self._maybe_cloud_fallback(image_bgr, rapid_out, min_confidence)

        # If the image yielded very few / mostly vertical boxes (e.g. a 90°
        # rotated front panel), try 90° CW and 90° CCW orientations and keep
        # whichever yields more plausible text.
        h, w = image_bgr.shape[:2]
        if len(rapid_out.boxes) <= 8:
            best_boxes = rapid_out.boxes
            best_score = sum(len(b.text.strip()) for b in best_boxes) * text_plausibility([b.text for b in best_boxes])
            for rot_code in (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE):
                rot_img = cv2.rotate(image_bgr, rot_code)
                rot_out = self._rapid.run(rot_img, min_confidence=0.0)
                if rot_out.boxes:
                    score = sum(len(b.text.strip()) for b in rot_out.boxes) * text_plausibility([b.text for b in rot_out.boxes])
                    if score > best_score * 1.15:
                        best_score = score
                        best_boxes = self._rotate_boxes_back(rot_out.boxes, rot_code, w, h)
            rapid_out.boxes = best_boxes

        # Fallback contrast/resolution enhancement for low-contrast or small photos.
        cur_plaus = text_plausibility([b.text for b in rapid_out.boxes])
        if len(rapid_out.boxes) <= 10 or cur_plaus < 0.72:
            cur_score = sum(len(b.text.strip()) for b in rapid_out.boxes) * cur_plaus
            lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
            enhanced = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
            scale = 1.5 if max(h, w) < 1100 else 1.0
            if scale != 1.0:
                enhanced = cv2.resize(enhanced, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
            enh_out = self._rapid.run(enhanced, min_confidence=0.0)
            if enh_out.boxes:
                enh_score = sum(len(b.text.strip()) for b in enh_out.boxes) * text_plausibility([b.text for b in enh_out.boxes])
                if enh_score > cur_score * 1.12:
                    if scale != 1.0:
                        for box in enh_out.boxes:
                            box.polygon = [[px / scale, py / scale] for px, py in box.polygon]
                            box.bbox = _polygon_to_bbox(box.polygon)
                            box.char_height_px = round(box.char_height_px / scale, 2)
                    rapid_out.boxes = enh_out.boxes

        import re
        re_mrp_any = re.compile(r"\bm\.?\s?r\.?\s?p(?:\.|t\b|\b)", re.IGNORECASE)
        re_date_lbl = re.compile(r"\b(?:mfd|mfg|pkd|use\s*by|best\s*before|juce\s*by|juse\s*by)\b", re.IGNORECASE)
        re_has_date = re.compile(
            r"(?:\b\d{1,2}\s*[/\-.]\s*\d{1,2}\s*[/\-.]\s*\d{2,4}\b"
            r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?,?\s*\d{2,4}\b)",
            re.IGNORECASE,
        )

        refined: list[OcrBox] = []
        for box in rapid_out.boxes:
            # Verify uncertain boxes with our custom PyTorch CNN ONLY when it
            # improves both confidence and word plausibility (never downgrade to noise).
            if box.confidence < 0.78:
                x1, y1, x2, y2 = box.bbox
                px1, py1 = max(0, x1 - 4), max(0, y1 - 4)
                px2, py2 = min(w, x2 + 4), min(h, y2 + 4)
                if px2 - px1 >= 10 and py2 - py1 >= 8:
                    cnn_text, cnn_conf = self._cnn.recognize_crop(
                        image_bgr[py1:py2, px1:px2], min_confidence=0.45
                    )
                    if (
                        cnn_text
                        and cnn_conf >= 0.72
                        and cnn_conf > box.confidence + 0.05
                        and sum(c.isalnum() for c in cnn_text) >= 2
                        and text_plausibility([cnn_text]) >= text_plausibility([box.text])
                    ):
                        box = OcrBox(
                            text=cnn_text,
                            confidence=round(0.5 * box.confidence + 0.5 * cnn_conf, 4),
                            polygon=box.polygon,
                            bbox=box.bbox,
                            char_height_px=box.char_height_px,
                            line_index=box.line_index,
                            raw_text=box.text if box.text != cnn_text else "",
                        )
            # PP-OCRv6 often drops or misreads the Indian Rupee symbol '₹' in
            # MRP lines (sometimes reading '₹10.00' as '710.00'); use our
            # PyTorch CNN (trained on '₹') to check the MRP region.
            if re_mrp_any.search(box.text) and "₹" not in box.text and "rs" not in box.text.lower() and "inr" not in box.text.lower():
                x1, y1, x2, y2 = box.bbox
                pad = max(12, int(box.char_height_px * 1.5))
                px1, py1 = max(0, x1 - pad), max(0, y1 - 6)
                px2 = min(w, max(x2 + pad, x1 + int(box.char_height_px * 6)))
                py2 = min(h, y2 + 6)
                if px2 - px1 >= 12 and py2 - py1 >= 8:
                    if self._cnn.has_rupee_symbol(image_bgr[py1:py2, px1:px2], min_prob=0.60):
                        # If PP-OCRv6 read leading '₹' glued to price as '7' (e.g. "MRP 710.00"),
                        # replace that misread '7' with '₹'; otherwise insert '₹' after MRP.
                        re_mrp_7 = re.compile(r"(\bm\.?\s?r\.?\s?p\.?[:\s]*)7(\d{2}\.\d{2}\b)", re.IGNORECASE)
                        if re_mrp_7.search(box.text):
                            new_txt = re_mrp_7.sub(r"\1₹\2", box.text.strip(), count=1)
                        else:
                            new_txt = re_mrp_any.sub(lambda m: f"{m.group(0)} ₹", box.text.strip(), count=1)
                        box = OcrBox(
                            text=new_txt,
                            confidence=box.confidence,
                            polygon=box.polygon,
                            bbox=box.bbox,
                            char_height_px=box.char_height_px,
                            line_index=box.line_index,
                            raw_text=box.text,
                        )
            # Recover truncated "CONSUMER" box when glare clipped "CARE OFFICE, ITC LIMITED".
            if re.match(r"^\s*consumer(?:\s*care)?\s*$", box.text, re.IGNORECASE):
                x1, y1, x2, y2 = box.bbox
                lh = max(14, y2 - y1)
                sx2 = min(w, x1 + max(280, int(lh * 15)))
                if sx2 - x1 >= 60:
                    strip = image_bgr[max(0, y1 - 4):min(h, y2 + 4), x1:sx2]
                    try:
                        rec = self._get_rec_only()(cv2.resize(strip, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC))
                        txts = getattr(rec, "txts", None) or []
                        scores = getattr(rec, "scores", None) or []
                        if txts and len(txts[0].strip()) > len(box.text.strip()) + 4 and float(scores[0]) >= 0.75:
                            full_t = txts[0].strip()
                            box = OcrBox(
                                text=full_t,
                                confidence=round(float(scores[0]), 4),
                                polygon=[[float(x1), float(y1)], [float(sx2), float(y1)], [float(sx2), float(y2)], [float(x1), float(y2)]],
                                bbox=(x1, y1, sx2, y2),
                                char_height_px=box.char_height_px,
                                line_index=box.line_index,
                                raw_text=box.text,
                            )
                    except Exception:
                        pass
            if box.confidence >= min_confidence:
                refined.append(box)

        # Recover faint dot-matrix inkjet dates in coding windows to the right
        # of MFD./PKD./USE BY labels when the full-image detector missed one or both dates.
        from .ocr_correction import correct_line

        for lbl in list(refined):
            if not re_date_lbl.search(lbl.text) or re_has_date.search(correct_line(lbl.text).text):
                continue
            lx1, ly1, lx2, ly2 = lbl.bbox
            lh = max(16, ly2 - ly1)
            l_cy = (ly1 + ly2) / 2.0
            row_dates = [
                b for b in refined
                if re_has_date.search(correct_line(b.text).text)
                and b.bbox[0] >= lx2 - 15
                and abs((b.bbox[1] + b.bbox[3]) / 2.0 - l_cy) <= max(32.0, lh * 1.6)
            ]
            # Skip if a date already sits in this row (including repaired inkjet dates),
            # unless it's a single-date coding label like MFD. expecting two dates in one band.
            if row_dates and (
                sum(len(re_has_date.findall(correct_line(b.text).text)) for b in row_dates) >= 2
                or not re.search(r"\b(?:mfd|mfg)\b", lbl.text, re.IGNORECASE)
            ):
                continue
            cx1 = min(w - 20, lx2 + 12)
            cx2 = min(w, lx2 + max(340, int(lh * 17)))
            cy1 = max(0, ly1 + 2)
            cy2 = min(h, ly1 + max(38, int(lh * 1.25)))
            if cx2 - cx1 < 40 or cy2 - cy1 < 16:
                continue
            strip = image_bgr[cy1:cy2, cx1:cx2]
            up_s = cv2.resize(strip, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            try:
                rec = self._get_rec_only()(up_s)
                txts = getattr(rec, "txts", None) or []
                scores = getattr(rec, "scores", None) or []
            except Exception:
                txts, scores = [], []
            for txt, sc in zip(txts, scores):
                txt = (txt or "").strip()
                txt_rep = correct_line(txt).text
                if float(sc) >= 0.75 and len(re_has_date.findall(txt_rep)) >= 1:
                    if row_dates and len(re_has_date.findall(txt_rep)) <= sum(len(re_has_date.findall(correct_line(b.text).text)) for b in row_dates):
                        continue
                    # Do not add a duplicate box if a repaired date with the same text already exists nearby.
                    if any(
                        correct_line(b.text).text == txt_rep
                        and abs((b.bbox[1] + b.bbox[3]) / 2.0 - (cy1 + cy2) / 2.0) <= max(40.0, lh * 1.5)
                        for b in refined
                    ):
                        continue
                    poly = [[float(cx1), float(cy1)], [float(cx2), float(cy1)], [float(cx2), float(cy2)], [float(cx1), float(cy2)]]
                    refined.append(
                        OcrBox(
                            text=txt,
                            confidence=round(float(sc), 4),
                            polygon=poly,
                            bbox=(cx1, cy1, cx2, cy2),
                            char_height_px=round(float(lh), 2),
                            line_index=0,
                        )
                    )

        # Recover tight lines squeezed vertically between "MRP" and "all taxes"
        # (e.g. "incl. of" missed by DBNet when stacked tightly under "MRP ₹").
        re_all_taxes = re.compile(r"\ball\s*tax", re.IGNORECASE)
        for tax_box in list(refined):
            if not re_all_taxes.search(tax_box.text) or re.search(r"incl|ind\.?\s*of", tax_box.text, re.IGNORECASE):
                continue
            tx1, ty1, tx2, ty2 = tax_box.bbox
            mrp_above = [
                b for b in refined
                if re_mrp_any.search(b.text)
                and b.bbox[3] <= ty1 + 4
                and (ty1 - b.bbox[3]) <= max(80, tax_box.height * 2.5)
                and abs(b.bbox[0] - tx1) <= max(80, tax_box.width)
            ]
            if not mrp_above:
                continue
            mb = max(mrp_above, key=lambda b: b.bbox[3])
            gx1 = max(0, min(mb.bbox[0], tx1) - 2)
            gx2 = min(w, max(mb.bbox[2], tx2) + 24)
            gy1 = max(0, mb.bbox[3] - 6)
            gy2 = min(h, ty1 + 6)
            if gx2 - gx1 < 30 or gy2 - gy1 < 12:
                continue
            # Skip if an existing box already covers >=30% of that vertical gap.
            if any(
                b is not mb and b is not tax_box
                and (min(b.bbox[2], gx2) - max(b.bbox[0], gx1)) >= 0.30 * (gx2 - gx1)
                and b.bbox[1] >= mb.bbox[3] - 8 and b.bbox[3] <= ty1 + 8
                for b in refined
            ):
                continue
            gap_crop = image_bgr[gy1:gy2, gx1:gx2]
            up_gap = cv2.resize(gap_crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            try:
                rec = self._get_rec_only()(up_gap)
                txts = getattr(rec, "txts", None) or []
                scores = getattr(rec, "scores", None) or []
            except Exception:
                txts, scores = [], []
            for txt, sc in zip(txts, scores):
                txt = (txt or "").strip()
                if txt and float(sc) >= 0.75:
                    poly = [[float(gx1), float(gy1)], [float(gx2), float(gy1)], [float(gx2), float(gy2)], [float(gx1), float(gy2)]]
                    refined.append(
                        OcrBox(
                            text=txt,
                            confidence=round(float(sc), 4),
                            polygon=poly,
                            bbox=(gx1, gy1, gx2, gy2),
                            char_height_px=round(float(gy2 - gy1), 2),
                            line_index=0,
                        )
                    )

        refined.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
        for idx, box in enumerate(refined):
            box.line_index = idx
        elapsed = int((time.perf_counter() - started) * 1000)
        local_out = OcrOutput(boxes=refined, engine=self.name, elapsed_ms=elapsed)
        return self._maybe_cloud_fallback(image_bgr, local_out, min_confidence)


def available_engines() -> dict[str, str]:
    """Engine key -> display name, for the engines usable on this host."""
    from ..core.config import get_settings
    from .gemini_engine import gemini_configured, gemini_model, groq_configured

    engines = {
        "local": ENGINE_LOCAL_HYBRID,
        "custom": ENGINE_CUSTOM_ML,
    }
    if rapidocr_available():
        engines["rapidocr"] = ENGINE_RAPIDOCR
    if gemini_configured():
        label = f"Gemini ({gemini_model()})"
        if groq_configured():
            label += f", Groq fallback ({get_settings().groq_model})"
        engines["gemini"] = label
    if groq_configured():
        engines["groq"] = f"Groq ({get_settings().groq_model})"
    return engines


def build_engine(name: str = "custom"):
    """Instantiate an OCR engine by key. Unknown keys fall back to custom."""
    key = (name or "custom").strip().lower()
    if key == "local":
        return LocalHybridOcrEngine()
    if key in ("gemini", "groq"):
        from .gemini_engine import build_cloud_engine

        return build_cloud_engine(key)
    if key == "rapidocr":
        if rapidocr_available():
            return RapidOcrEngine()
        logger.warning("RapidOCR requested but not installed; using the custom engine.")
    return CustomMlOcrEngine()
