"""Gemini engine integration, exercised with a fake engine (no network)."""

from __future__ import annotations

from metriguard.core.enums import DeclarationField as DF
from metriguard.core.enums import ExtractionSource
from metriguard.perception.ocr_engine import OcrBox, OcrOutput, available_engines
from metriguard.pipeline import UploadedImage, run_inspection


class FakeGemini:
    name = "Gemini (fake)"

    def __init__(self, lines, fields):
        self.lines, self.fields = lines, fields

    def run(self, image, min_confidence=0.0):
        boxes = [
            OcrBox(text=t, confidence=0.95, polygon=[[0, i * 30], [400, i * 30], [400, i * 30 + 24], [0, i * 30 + 24]],
                   bbox=(0, i * 30, 400, i * 30 + 24), char_height_px=24.0, line_index=i)
            for i, t in enumerate(self.lines)
        ]
        return OcrOutput(boxes=boxes, engine=self.name, fields=dict(self.fields))


def _upload(scenarios):
    name, cat, data = scenarios[0].images[0]
    return [UploadedImage(filename=name, category=cat, data=data)]


def test_grounded_vision_fields_fill_gaps_with_provenance(scenarios):
    engine = FakeGemini(
        ["ACME TEA", "Helpline care@acmetea.in"],
        {"CONSUMER_CARE": "care@acmetea.in", "BRAND_NAME": "ACME TEA"},
    )
    outcome = run_inspection(_upload(scenarios), ocr_engine=engine)
    cand = outcome.extraction.get(DF.CONSUMER_CARE)
    assert cand is not None and "care@acmetea.in" in cand.value
    if cand.source is ExtractionSource.LLM_ASSIST:
        assert cand.ref is not None and cand.ref.ocr_index == 1


def test_vision_fields_absent_from_the_transcription_are_rejected(scenarios):
    engine = FakeGemini(["ACME TEA"], {"COUNTRY_OF_ORIGIN": "Switzerland"})
    outcome = run_inspection(_upload(scenarios), ocr_engine=engine)
    assert not outcome.extraction.has(DF.COUNTRY_OF_ORIGIN)


def test_gemini_is_offered_only_with_a_key(monkeypatch):
    from metriguard.core.config import get_settings

    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()
    assert "gemini" not in available_engines()
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    get_settings.cache_clear()
    assert "gemini" in available_engines()
    get_settings.cache_clear()


def test_model_boxes_in_odd_shapes_are_parsed():
    from metriguard.perception.gemini_engine import _to_output

    data = {"lines": [
        {"text": "A", "box_2d": [100, 100, 150, 500]},
        {"text": "B", "box_2d": "[200, 100, 250, 500]"},
        {"text": "C", "box_2d": [[100, 300], [500, 350]]},
        {"text": "D"},
    ], "fields": {"BRAND_NAME": "A", "NOPE": "x"}}
    out = _to_output(data, 1000, 1000, "test", 0.0)
    by = {b.text: b for b in out.boxes}
    assert by["A"].bbox == (100, 100, 500, 150)
    assert by["B"].bbox == (100, 200, 500, 250)
    assert by["C"].bbox == (100, 300, 500, 350)
    assert by["D"].char_height_px == 50.0          # median, not the image height
    assert out.fields == {"BRAND_NAME": "A"}


def test_fallback_uses_the_next_engine_when_the_first_fails():
    import numpy as np

    from metriguard.perception.gemini_engine import FallbackEngine

    class Down:
        name, parallel_safe = "Gemini (down)", True

        def run(self, image, min_confidence=0.0):
            return OcrOutput(engine=self.name, error="503 UNAVAILABLE")

    good = FakeGemini(["ACME TEA"], {})
    good.parallel_safe = True
    out = FallbackEngine([Down(), good]).run(np.zeros((100, 100, 3), np.uint8))
    assert out.ok and out.engine == "Gemini (fake)"
    both_down = FallbackEngine([Down(), Down()]).run(np.zeros((100, 100, 3), np.uint8))
    assert not both_down.ok and "503" in both_down.error


def _make_hybrid_stub(local_out: OcrOutput, cloud_engine):
    """Build a LocalHybridOcrEngine without loading heavy ONNX/CNN weights."""
    from metriguard.perception.ocr_engine import LocalHybridOcrEngine

    eng = object.__new__(LocalHybridOcrEngine)
    eng._cnn = None
    eng._rapid = None
    eng._rec_only = None
    eng._cloud_cache_key = "test"
    eng._cloud_engine = cloud_engine
    eng._get_cloud_fallback = lambda: cloud_engine
    return eng


def test_local_hybrid_skips_cloud_when_local_output_is_plausible(monkeypatch):
    import numpy as np

    from metriguard.core.config import get_settings

    monkeypatch.setenv("CLOUD_FALLBACK", "true")
    get_settings.cache_clear()
    try:
        called = []

        class SpyCloud:
            name = "Gemini (spy)"

            def run(self, image, min_confidence=0.0):
                called.append(True)
                return OcrOutput(engine=self.name)

        plausible = FakeGemini(
            ["Maximum Retail Price: Rs. 249.00", "Net Quantity: 500 g"], {}
        ).run(np.zeros((100, 100, 3), np.uint8))
        eng = _make_hybrid_stub(plausible, SpyCloud())
        out = eng._maybe_cloud_fallback(np.zeros((100, 100, 3), np.uint8), plausible, 0.3)
        assert out is plausible
        assert not called
    finally:
        get_settings.cache_clear()


def test_local_hybrid_falls_back_to_gemini_then_groq_preserving_fields(monkeypatch):
    import numpy as np

    from metriguard.core.config import get_settings
    from metriguard.perception.gemini_engine import FallbackEngine

    monkeypatch.setenv("CLOUD_FALLBACK", "true")
    get_settings.cache_clear()
    try:
        class GeminiDown:
            name, parallel_safe = "Gemini (down)", True

            def run(self, image, min_confidence=0.0):
                return OcrOutput(engine=self.name, error="503 UNAVAILABLE")

        groq_ok = FakeGemini(
            ["Maximum Retail Price: Rs. 120.00", "Net Quantity: 250 g"],
            {"RETAIL_SALE_PRICE": "Rs. 120.00"},
        )
        groq_ok.name = "Groq (fake)"
        groq_ok.parallel_safe = True

        chain = FallbackEngine([GeminiDown(), groq_ok])
        eng = _make_hybrid_stub(OcrOutput(engine="Local"), chain)
        empty = OcrOutput(engine=eng.name, boxes=[])
        out = eng._maybe_cloud_fallback(np.zeros((100, 100, 3), np.uint8), empty, 0.3)
        assert out.ok
        assert "Groq (fake)" in out.engine and "fallback from" in out.engine
        assert out.fields == {"RETAIL_SALE_PRICE": "Rs. 120.00"}

        noisy = FakeGemini(["!@#$ %^&* ()_+"], {}).run(np.zeros((100, 100, 3), np.uint8))
        out2 = eng._maybe_cloud_fallback(np.zeros((100, 100, 3), np.uint8), noisy, 0.3)
        assert out2.ok and "Groq (fake)" in out2.engine
    finally:
        get_settings.cache_clear()


def test_local_hybrid_respects_cloud_fallback_false(monkeypatch):
    import numpy as np

    from metriguard.core.config import get_settings
    from metriguard.perception.ocr_engine import LocalHybridOcrEngine

    monkeypatch.setenv("CLOUD_FALLBACK", "false")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    get_settings.cache_clear()
    try:
        eng = object.__new__(LocalHybridOcrEngine)
        eng._cloud_cache_key = None
        eng._cloud_engine = None
        assert eng._get_cloud_fallback() is None
    finally:
        get_settings.cache_clear()


def test_local_hybrid_returns_local_output_if_cloud_raises(monkeypatch):
    import numpy as np

    from metriguard.core.config import get_settings

    monkeypatch.setenv("CLOUD_FALLBACK", "true")
    get_settings.cache_clear()
    try:
        class Boom:
            name = "Gemini (boom)"

            def run(self, image, min_confidence=0.0):
                raise RuntimeError("network down")

        noisy = FakeGemini(["!@#$ %^&* ()_+"], {}).run(np.zeros((100, 100, 3), np.uint8))
        eng = _make_hybrid_stub(noisy, Boom())
        out = eng._maybe_cloud_fallback(np.zeros((100, 100, 3), np.uint8), noisy, 0.3)
        assert out is noisy
    finally:
        get_settings.cache_clear()
