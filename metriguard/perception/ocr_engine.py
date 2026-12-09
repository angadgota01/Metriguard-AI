"""OCR engine abstraction.

Default engine: **CustomMlOcrEngine** — a custom-trained MLP character
recognition model with OpenCV line/glyph segmentation, trained from scratch
on synthetic multi-font glyph data (``metriguard.ml.train``). It runs fully
offline with no pretrained third-party weights.

Optional engine: **RapidOCR** (PP-OCR ONNX via onnxruntime). It is *not* a
hard dependency — install ``requirements-extras.txt`` to enable it. It is far
more robust on real-world phone photographs of glossy, curved packaging and
is offered so an inspector can cross-check the custom model, or so the field
benchmark can compare the two engines side by side.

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

#: Engine keys accepted by :func:`build_engine` and the ``OCR_ENGINE`` setting.
ENGINE_CHOICES = {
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


def available_engines() -> dict[str, str]:
    """Engine key -> display name, for the engines usable on this host."""
    from ..core.config import get_settings
    from .gemini_engine import gemini_configured, gemini_model, groq_configured

    engines = {}
    if gemini_configured():
        label = f"Gemini ({gemini_model()})"
        if groq_configured():
            label += f", Groq fallback ({get_settings().groq_model})"
        engines["gemini"] = label
    if groq_configured():
        engines["groq"] = f"Groq ({get_settings().groq_model})"
    engines["custom"] = ENGINE_CUSTOM_ML
    if rapidocr_available():
        engines["rapidocr"] = ENGINE_RAPIDOCR
    return engines


def build_engine(name: str = "custom"):
    """Instantiate an OCR engine by key. Unknown keys fall back to custom."""
    key = (name or "custom").strip().lower()
    if key in ("gemini", "groq"):
        from .gemini_engine import build_cloud_engine

        return build_cloud_engine(key)
    if key == "rapidocr":
        if rapidocr_available():
            return RapidOcrEngine()
        logger.warning("RapidOCR requested but not installed; using the custom engine.")
    return CustomMlOcrEngine()
