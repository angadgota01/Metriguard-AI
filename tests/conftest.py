"""Shared pytest fixtures.

Tests run against an isolated temporary SQLite database so they never touch a
developer's working data, and share one OCR engine because loading the ONNX
models per test would dominate the runtime.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session", autouse=True)
def isolated_database(tmp_path_factory):
    """Point the whole test session at a throwaway database."""
    db_path = tmp_path_factory.mktemp("db") / "test_metriguard.db"
    os.environ["DATABASE_URL"] = f"sqlite:///{db_path}"
    os.environ["SEED_DEMO_DATA"] = "false"
    os.environ["PROVIDER"] = "none"
    os.environ["GEMINI_API_KEY"] = ""
    os.environ["GROQ_API_KEY"] = ""
    os.environ["ALLOW_LOCAL_ENGINES"] = "true"   # tests run offline

    from metriguard.core.config import get_settings

    get_settings.cache_clear()

    from metriguard.core.database import init_db

    init_db(seed=False)
    yield db_path


@pytest.fixture(scope="session")
def ocr_engine():
    """One shared OCR engine for the session (model load is ~0.2s)."""
    from metriguard.perception.ocr_engine import build_engine

    return build_engine()


@pytest.fixture(scope="session")
def scenarios():
    from metriguard.demo.generator import cached_scenarios

    return cached_scenarios()


@pytest.fixture(scope="session")
def compliant_label(scenarios):
    """PNG bytes of the fully compliant demonstration label."""
    return scenarios[0].images[0][2]


@pytest.fixture(scope="session")
def compliant_pages(ocr_engine, compliant_label):
    """OCR output for the compliant label, as the extractor consumes it."""
    import cv2
    import numpy as np

    from metriguard.interpretation.extractor import PageOcr
    from metriguard.perception.preprocessing import preprocess

    image = cv2.imdecode(np.frombuffer(compliant_label, np.uint8), cv2.IMREAD_COLOR)
    pre = preprocess(image)
    result = ocr_engine.run(pre.processed, 0.3)
    return [PageOcr(image_key="front", category="FRONT", boxes=result.boxes)]


def make_pages(text_lines: list[str], category: str = "FRONT"):
    """Build synthetic OCR pages from plain text, bypassing image rendering.

    Lets extraction and rule tests run deterministically and fast without
    depending on OCR accuracy.
    """
    from metriguard.interpretation.extractor import PageOcr
    from metriguard.perception.ocr_engine import OcrBox

    boxes = []
    for i, line in enumerate(text_lines):
        top = 40 + i * 50
        width = max(40, len(line) * 14)
        polygon = [[40, top], [40 + width, top], [40 + width, top + 34], [40, top + 34]]
        boxes.append(
            OcrBox(
                text=line, confidence=0.97, polygon=polygon,
                bbox=(40, top, 40 + width, top + 34),
                char_height_px=34.0, line_index=i,
            )
        )
    return [PageOcr(image_key="front", category=category, boxes=boxes)]


@pytest.fixture
def pages_factory():
    return make_pages
