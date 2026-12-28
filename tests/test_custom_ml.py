"""Tests for the custom self-made ML models (Character OCR + Field Retriever)."""

from __future__ import annotations

import cv2
import numpy as np

from metriguard.core.enums import DeclarationField as DF
from metriguard.ml.char_ocr import CustomMlOcrEngine, ENGINE_CUSTOM_ML
from metriguard.ml.field_retriever import CustomFieldRetriever, NONE_LABEL
from metriguard.perception.ocr_engine import (
    ENGINE_LOCAL_HYBRID, LocalHybridOcrEngine, build_engine,
)
from metriguard.perception.preprocessing import preprocess


def test_build_engine_returns_custom_ml_engine():
    engine = build_engine()
    assert isinstance(engine, CustomMlOcrEngine)
    assert engine.name == ENGINE_CUSTOM_ML
    assert engine._backend == "cnn"


def test_build_local_hybrid_engine(compliant_label):
    engine = build_engine("local")
    assert isinstance(engine, LocalHybridOcrEngine)
    assert engine.name == ENGINE_LOCAL_HYBRID
    img = cv2.imdecode(np.frombuffer(compliant_label, np.uint8), cv2.IMREAD_COLOR)
    out = engine.run(preprocess(img).processed, min_confidence=0.3)
    assert out.ok
    text = out.full_text.upper()
    assert "NUTRIWAVE" in text
    assert "249.00" in text


def test_custom_field_retriever_classifies_declarations():
    retriever = CustomFieldRetriever()

    cases = [
        ("Maximum Retail Price: Rs. 249.00", DF.RETAIL_SALE_PRICE.value),
        ("Net Quantity: 500 g", DF.NET_QUANTITY.value),
        ("Manufactured by: NutriWave Foods Pvt Ltd", DF.MANUFACTURER_NAME.value),
        ("Plot 14, MIDC Industrial Estate, Pune, Maharashtra 411019", DF.MANUFACTURER_ADDRESS.value),
        ("Imported by: Continental Gourmet Imports Pvt Ltd", DF.IMPORTER_NAME.value),
        ("Mfg Date: 03/2026", DF.MANUFACTURE_DATE.value),
        ("Best Before: 12 months from date of packaging", DF.BEST_BEFORE.value),
        ("Consumer Care: care@nutriwave.in | 1800-123-4567", DF.CONSUMER_CARE.value),
        ("Country of Origin: India", DF.COUNTRY_OF_ORIGIN.value),
        ("Generic Name: Rolled Oats", DF.GENERIC_NAME.value),
        ("Store in a cool and dry place", NONE_LABEL),
    ]

    for line, expected in cases:
        label, conf = retriever.predict_line(line)
        assert label == expected, f"Expected {expected} for {line!r}, got {label!r}"
        assert conf >= 0.45


def test_custom_ml_ocr_reads_compliant_label(compliant_label):
    engine = build_engine()
    img = cv2.imdecode(np.frombuffer(compliant_label, np.uint8), cv2.IMREAD_COLOR)
    out = engine.run(preprocess(img).processed, min_confidence=0.3)

    assert out.ok
    assert out.engine == ENGINE_CUSTOM_ML
    text = out.full_text.upper()
    assert "NUTRIWAVE OATS" in text
    assert "249.00" in text
    assert "500" in text
    assert "03/2026" in text


def test_field_training_corpus_has_zero_verbatim_overlap_after_dedup():
    from sklearn.model_selection import train_test_split

    from metriguard.ml.train import _build_field_training_corpus, _deduplicate_corpus

    raw_texts, raw_labels = _build_field_training_corpus()
    texts, labels = _deduplicate_corpus(raw_texts, raw_labels)
    X_train, X_val, _, _ = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42
    )
    assert len(texts) == len(set(texts))
    assert set(X_train).isdisjoint(set(X_val))


def test_field_retriever_handles_generic_name_and_import_date():
    retriever = CustomFieldRetriever()

    cases = [
        ("Description: Carbonated Fruit Beverage", DF.GENERIC_NAME.value, "Carbonated Fruit Beverage"),
        ("Product: Dark Chocolate Bar 70%", DF.GENERIC_NAME.value, "Dark Chocolate Bar 70%"),
        ("Imported on: 06/2026", DF.IMPORT_DATE.value, "06/2026"),
        ("DOI: 11/2025", DF.IMPORT_DATE.value, "11/2025"),
        ("Date of Import: 03/2026", DF.IMPORT_DATE.value, "03/2026"),
    ]
    for line, expected_label, expected_value in cases:
        label, conf = retriever.predict_line(line)
        assert label == expected_label, f"Expected {expected_label} for {line!r}, got {label!r} ({conf:.2f})"
        assert conf >= 0.45
        assert retriever.extract_value(label, line) == expected_value
