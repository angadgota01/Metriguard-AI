"""Gemini vision engine.

One call per photograph to a Gemini model (default ``gemini-3.5-flash-lite``)
returns two things:

* every line of printed text with its bounding box, so the rest of the
  pipeline (evidence crops, character height, rule engine) works unchanged;
* the Legal Metrology declaration fields read directly by the model.

The model only reads the label. Compliance is still decided by the
deterministic rule engine.
"""

from __future__ import annotations

import json
import logging
import time

import cv2
import numpy as np

from ..core.config import get_settings
from .ocr_engine import OcrBox, OcrOutput

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
ENGINE_GEMINI = "Gemini vision"

FIELD_KEYS = [
    "BRAND_NAME", "GENERIC_NAME", "NET_QUANTITY", "RETAIL_SALE_PRICE",
    "UNIT_SALE_PRICE", "MANUFACTURER_NAME", "MANUFACTURER_ADDRESS",
    "PACKER_NAME", "PACKER_ADDRESS", "IMPORTER_NAME", "IMPORTER_ADDRESS",
    "MANUFACTURE_DATE", "PACKING_DATE", "IMPORT_DATE", "BEST_BEFORE",
    "CONSUMER_CARE", "COUNTRY_OF_ORIGIN",
]

PROMPT = """You are reading a photograph of a packaged product label for an Indian
Legal Metrology inspection.

1. "lines": transcribe EVERY line of printed text exactly as printed, top to
   bottom, in its original language. Do not correct, translate or invent text.
   For each line give "box_2d" as [ymin, xmin, ymax, xmax] normalised to 0-1000.
2. "fields": the declaration values exactly as printed (copy the wording,
   e.g. "Rs. 249.00" or "500 g"). Use "" when a field is not visible.
   RETAIL_SALE_PRICE is the MRP. CONSUMER_CARE is the phone/email/address for
   complaints. Dates keep their printed form.
"""


def _schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "lines": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "box_2d": {"type": "array", "items": {"type": "integer"}},
                    },
                    "required": ["text", "box_2d"],
                },
            },
            "fields": {
                "type": "object",
                "properties": {k: {"type": "string"} for k in FIELD_KEYS},
            },
        },
        "required": ["lines", "fields"],
    }


def _parse_box(box) -> list[float] | None:
    """[ymin, xmin, ymax, xmax] from whatever shape the model returned."""
    import re

    if isinstance(box, dict):
        keys = [("ymin", "xmin", "ymax", "xmax"), ("y1", "x1", "y2", "x2"), ("top", "left", "bottom", "right")]
        for k in keys:
            if all(x in box for x in k):
                box = [box[x] for x in k]
                break
        else:
            return None
    if isinstance(box, str):
        box = re.findall(r"-?\d+(?:\.\d+)?", box)
    if isinstance(box, (list, tuple)) and len(box) == 1 and isinstance(box[0], (list, tuple, str)):
        return _parse_box(box[0])
    if isinstance(box, (list, tuple)) and len(box) == 2 and all(isinstance(b, (list, tuple)) for b in box):
        box = [box[0][1], box[0][0], box[1][1], box[1][0]]       # [[x1,y1],[x2,y2]]
    try:
        vals = [float(v) for v in box]
    except (TypeError, ValueError):
        return None
    return vals if len(vals) in (3, 4) else None


def _to_output(data: dict, w: int, h: int, engine: str, started: float) -> OcrOutput:
    """Convert the model's JSON (lines with 0-1000 boxes, fields) to OcrOutput."""
    parsed: list[tuple[str, list[float] | None]] = []
    for item in data.get("lines", []) or []:
        if isinstance(item, str):
            item = {"text": item}
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        if text:
            parsed.append((text, _parse_box(item.get("box_2d") or item.get("box") or item.get("bbox"))))

    # Normalised 0-1000 is requested; treat larger values as pixel coordinates.
    pixel_mode = any(b and max(b) > 1000 for _, b in parsed)
    boxes: list[OcrBox] = []
    unboxed: list[str] = []
    for text, b in parsed:
        if b is None:
            unboxed.append(text)
            continue
        if len(b) == 3:
            # Some models omit xmax: estimate it from the text length, taking
            # a character as ~0.55 of the line height.
            y1, x1, y2 = b
            scale_y = 1.0 if pixel_mode else h / 1000
            scale_x = 1.0 if pixel_mode else w / 1000
            width_px = len(text) * 0.55 * abs(y2 - y1) * scale_y
            x2 = x1 + width_px / scale_x
        else:
            y1, x1, y2, x2 = b
        y1, y2 = sorted((y1, y2))
        x1, x2 = sorted((x1, x2))
        if pixel_mode:
            bx = (int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2)))
        else:
            c = lambda v: max(0.0, min(1000.0, v))
            bx = (int(c(x1) * w / 1000), int(c(y1) * h / 1000),
                  int(np.ceil(c(x2) * w / 1000)), int(np.ceil(c(y2) * h / 1000)))
        bx = (max(0, bx[0]), max(0, bx[1]), min(w, max(bx[2], bx[0] + 1)), min(h, max(bx[3], bx[1] + 1)))
        boxes.append(_box(text, bx))

    # Lines without a usable box keep the whole image as evidence, but take
    # the median measured line height so font-size checks are not distorted.
    heights = [b.char_height_px for b in boxes]
    median_h = float(np.median(heights)) if heights else max(1.0, h / 40)
    for text in unboxed:
        box = _box(text, (0, 0, w, h))
        box.char_height_px = median_h
        boxes.append(box)

    boxes.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
    for i, b in enumerate(boxes):
        b.line_index = i
    fields = data.get("fields") or {}
    if not isinstance(fields, dict):
        fields = {}
    return OcrOutput(
        boxes=boxes, engine=engine,
        elapsed_ms=int((time.perf_counter() - started) * 1000),
        fields={k: str(v).strip() for k, v in fields.items()
                if k in FIELD_KEYS and v is not None and str(v).strip()},
    )


def _box(text: str, bx: tuple[int, int, int, int]) -> OcrBox:
    x1, y1, x2, y2 = bx
    return OcrBox(
        text=text, confidence=0.95,
        polygon=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        bbox=bx, char_height_px=float(max(1, y2 - y1)),
    )


TRANSIENT_MARKERS = ("429", "500", "502", "503", "504", "UNAVAILABLE", "RESOURCE_EXHAUSTED",
                     "overloaded", "high demand", "timed out", "Timeout")


def _with_retries(call, attempts: int = 4):
    """Retry transient API errors (overload, rate limit, timeouts) with backoff."""
    delay = 1.5
    for attempt in range(attempts):
        try:
            return call()
        except Exception as exc:
            transient = any(m.lower() in str(exc).lower() for m in TRANSIENT_MARKERS)
            if not transient or attempt == attempts - 1:
                raise
            logger.warning("Transient API error (attempt %d): %s", attempt + 1, str(exc)[:160])
            time.sleep(delay)
            delay *= 2


def _jpeg(image_bgr: np.ndarray) -> bytes | None:
    ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return buf.tobytes() if ok else None


def gemini_configured() -> bool:
    return bool(get_settings().gemini_api_key.strip())


def gemini_model() -> str:
    model = (get_settings().model or "").strip()
    return model if model.lower().startswith("gemini") else DEFAULT_MODEL


class GeminiEngine:
    """OCR + field extraction through the Gemini API."""

    name = ENGINE_GEMINI
    parallel_safe = True

    def __init__(self) -> None:
        from google import genai

        settings = get_settings()
        if not settings.gemini_api_key.strip():
            raise RuntimeError("GEMINI_API_KEY is not set.")
        self._client = genai.Client(api_key=settings.gemini_api_key.strip())
        self.model = gemini_model()
        self.name = f"Gemini ({self.model})"

    def run(self, image_bgr: np.ndarray, min_confidence: float = 0.0) -> OcrOutput:
        from google.genai import types

        started = time.perf_counter()
        h, w = image_bgr.shape[:2]
        jpeg = _jpeg(image_bgr)
        if jpeg is None:
            return OcrOutput(engine=self.name, error="Could not encode the image.")
        try:
            response = _with_retries(lambda: self._client.models.generate_content(
                model=self.model,
                contents=[
                    types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"),
                    PROMPT,
                ],
                config=types.GenerateContentConfig(
                    temperature=0,
                    response_mime_type="application/json",
                    response_schema=_schema(),
                    thinking_config=types.ThinkingConfig(thinking_level="minimal"),
                ),
            ))
            data = json.loads(response.text or "{}")
        except Exception as exc:
            logger.exception("Gemini request failed")
            return OcrOutput(
                engine=self.name,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
                error=f"Gemini request failed: {exc}",
            )

        return _to_output(data, w, h, self.name, started)


# --------------------------------------------------------------------------- #
# Groq (fallback)
# --------------------------------------------------------------------------- #
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

GROQ_PROMPT = PROMPT + """
Reply with ONE JSON object only, no prose, shaped exactly like:
{"lines": [{"text": "...", "box_2d": [ymin, xmin, ymax, xmax]}],
 "fields": {""" + ", ".join(f'"{k}": ""' for k in FIELD_KEYS) + """}}
"""


def groq_configured() -> bool:
    return bool(get_settings().groq_api_key.strip())


class GroqEngine:
    """OCR + field extraction through Groq's OpenAI-compatible vision API."""

    parallel_safe = True

    def __init__(self) -> None:
        settings = get_settings()
        if not settings.groq_api_key.strip():
            raise RuntimeError("GROQ_API_KEY is not set.")
        self._key = settings.groq_api_key.strip()
        self.model = settings.groq_model
        self.name = f"Groq ({self.model})"

    def run(self, image_bgr: np.ndarray, min_confidence: float = 0.0) -> OcrOutput:
        import base64

        try:
            import httpx
        except ImportError:
            import httpx2 as httpx

        started = time.perf_counter()
        h, w = image_bgr.shape[:2]
        jpeg = _jpeg(image_bgr)
        if jpeg is None:
            return OcrOutput(engine=self.name, error="Could not encode the image.")
        body = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": GROQ_PROMPT},
                    {"type": "image_url", "image_url": {
                        "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}},
                ],
            }],
        }
        try:
            def _post():
                resp = httpx.post(GROQ_URL, json=body, timeout=120,
                                  headers={"Authorization": f"Bearer {self._key}"})
                resp.raise_for_status()
                return resp

            r = _with_retries(_post)
            content = r.json()["choices"][0]["message"]["content"] or "{}"
            data = json.loads(content[content.find("{"): content.rfind("}") + 1] or "{}")
        except Exception as exc:
            detail = ""
            if isinstance(exc, httpx.HTTPStatusError):
                detail = f" ({exc.response.status_code}: {exc.response.text[:200]})"
            logger.exception("Groq request failed")
            return OcrOutput(
                engine=self.name,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
                error=f"Groq request failed: {exc.__class__.__name__}{detail}",
            )
        return _to_output(data, w, h, self.name, started)


class FallbackEngine:
    """Try each engine in order; use the first that returns text."""

    def __init__(self, engines: list) -> None:
        self.engines = engines
        self.name = " -> ".join(e.name for e in engines)
        self.parallel_safe = all(getattr(e, "parallel_safe", False) for e in engines)

    def run(self, image_bgr: np.ndarray, min_confidence: float = 0.0) -> OcrOutput:
        errors: list[str] = []
        for engine in self.engines:
            out = engine.run(image_bgr, min_confidence)
            if out.ok:
                if errors:
                    logger.warning("Fell back to %s after: %s", engine.name, "; ".join(errors))
                return out
            errors.append(out.error or f"{engine.name} returned no text")
        return OcrOutput(engine=self.name, error="; ".join(errors))


def build_cloud_engine(primary: str = "gemini"):
    """Gemini with Groq fallback (or Groq alone), depending on configured keys."""
    order = ["gemini", "groq"] if primary == "gemini" else ["groq", "gemini"]
    engines = []
    for key in order:
        if key == "gemini" and gemini_configured():
            engines.append(GeminiEngine())
        elif key == "groq" and groq_configured():
            engines.append(GroqEngine())
    if not engines:
        raise RuntimeError("Neither GEMINI_API_KEY nor GROQ_API_KEY is set.")
    return engines[0] if len(engines) == 1 else FallbackEngine(engines)
