"""End-to-end acceptance: UPLOAD → OCR → EXTRACTION → RULES → VIOLATION →
REVIEW → REPORT, plus the five demonstration scenarios.
"""

from __future__ import annotations

import pytest
from sqlalchemy import func, select

from metriguard.core.database import session_scope
from metriguard.core.enums import (
    CheckResult as CR, ComplianceVerdict, ImageCategory, Severity, ViolationStatus,
)
from metriguard.core.models import (
    ComplianceCheck, Declaration, Evidence, Inspection, InspectionImage,
    OcrResult, Product, Violation,
)
from metriguard.core.repository import (
    dashboard_summary, inspection_violations, record_review_decision,
)
from metriguard.demo.generator import scenario_calibration
from metriguard.pipeline import (
    ImageValidationError, UploadedImage, persist_inspection, run_inspection,
    validate_upload,
)
from metriguard.reporting.data import build_report_payload
from metriguard.reporting.docx_report import generate_docx
from metriguard.reporting.pdf import generate_pdf


def _uploads(scenario):
    return [
        UploadedImage(filename=name, data=data, category=category)
        for name, category, data in scenario.images
    ]


# --------------------------------------------------------------------------- #
# Full acceptance workflow
# --------------------------------------------------------------------------- #
def test_full_workflow_upload_to_report(ocr_engine, scenarios):
    scenario = next(s for s in scenarios if s.key == "DEMO_2_MISSING")

    # 1. UPLOAD - validation accepts a genuine image
    uploads = _uploads(scenario)
    for upload in uploads:
        assert validate_upload(upload) in {"image/png", "image/jpeg", "image/webp"}

    # 2. OCR + 3. EXTRACTION + 4. RULES
    outcome = run_inspection(uploads, ocr_engine=ocr_engine, demo_scenario=scenario.key)

    assert outcome.pages and outcome.pages[0].ocr.ok
    assert outcome.extraction.fields, "declarations must be extracted"
    assert outcome.engine_result.evaluations, "rules must be evaluated"
    assert outcome.engine_result.errors == []

    # 5. VIOLATION
    assert outcome.engine_result.failures, "this scenario must produce failures"
    assert outcome.verdict is ComplianceVerdict.NON_COMPLIANT

    # 6. PERSIST
    inspection_id, reference = persist_inspection(
        outcome, user_id=None, username="pytest",
        location="Acceptance test", remarks="End-to-end run", is_demo=True,
    )
    assert reference.startswith("INS-")

    with session_scope() as session:
        assert session.get(Inspection, inspection_id) is not None
        for model in (InspectionImage, OcrResult, Declaration, ComplianceCheck, Violation):
            count = session.execute(
                select(func.count()).select_from(model).where(
                    getattr(model, "inspection_id", model.id) == inspection_id
                    if hasattr(model, "inspection_id") else model.id == model.id
                )
            ).scalar()
            assert count > 0, f"{model.__tablename__} should have rows"

    # 7. EVIDENCE - every finding must be able to prove itself
    violations = inspection_violations(inspection_id)
    assert violations
    for violation in violations:
        assert violation.evidence, f"{violation.rule_id} has no evidence attached"
        assert any(e.crop_data for e in violation.evidence)

    # 8. REVIEW - the human decides
    target = violations[0]
    record_review_decision(
        target.id, decision="Confirmed by inspector",
        new_status=ViolationStatus.CONFIRMED,
        reviewer_id=None, reviewer_name="Acceptance Tester",
        comment="Confirmed during the acceptance run.",
    )
    reviewed = [v for v in inspection_violations(inspection_id) if v.id == target.id][0]
    assert reviewed.status == ViolationStatus.CONFIRMED.value
    assert reviewed.decisions

    # 9. REPORT - both formats
    payload = build_report_payload(inspection_id, generated_by="Acceptance Tester")
    assert generate_pdf(payload).startswith(b"%PDF-")
    assert generate_docx(payload)[:2] == b"PK"

    # 10. DASHBOARD reflects the new record
    assert dashboard_summary()["total"] >= 1


# --------------------------------------------------------------------------- #
# The five demonstration scenarios
# --------------------------------------------------------------------------- #
def test_demo_1_compliant(ocr_engine, scenarios):
    scenario = scenarios[0]
    outcome = run_inspection(
        _uploads(scenario), ocr_engine=ocr_engine,
        calibration=scenario_calibration(scenario),
    )
    assert outcome.verdict is ComplianceVerdict.COMPLIANT
    assert outcome.engine_result.failures == []
    assert outcome.score.overall >= 85


def test_demo_2_missing_declarations(ocr_engine, scenarios):
    outcome = run_inspection(_uploads(scenarios[1]), ocr_engine=ocr_engine)

    assert outcome.verdict is ComplianceVerdict.NON_COMPLIANT
    failed = {e.rule_id for e in outcome.engine_result.failures}
    assert {"LM-PC-009", "LM-PC-013", "LM-PC-007"} <= failed
    assert any(
        e.severity is Severity.CRITICAL for e in outcome.engine_result.failures
    )


def test_demo_3_readability_defers_to_field_verification(ocr_engine, scenarios):
    outcome = run_inspection(_uploads(scenarios[2]), ocr_engine=ocr_engine)

    reviews = {e.rule_id for e in outcome.engine_result.reviews}
    assert "LM-PC-015" in reviews, "font size must be referred, not asserted"

    font = next(
        e for e in outcome.engine_result.evaluations if e.rule_id == "LM-PC-015"
    )
    assert font.result is CR.REQUIRES_HUMAN_REVIEW
    assert font.outcome.details.get("calibrated") is False


def test_demo_3_illegible_fine_print_is_not_read_as_absent(ocr_engine, scenarios):
    """The fine print is unreadable to the custom engine. That must not turn
    into findings that declarations are missing: the expected verdict is
    Review required, not Non-compliant."""
    outcome = run_inspection(_uploads(scenarios[2]), ocr_engine=ocr_engine)

    assert outcome.partial_illegibility
    assert not outcome.engine_result.failures
    assert outcome.verdict is ComplianceVerdict.REVIEW_REQUIRED


def test_legible_labels_are_not_flagged_as_partly_illegible(ocr_engine, scenarios):
    for scenario in (scenarios[0], scenarios[1], scenarios[4]):
        outcome = run_inspection(_uploads(scenario), ocr_engine=ocr_engine)
        assert not outcome.partial_illegibility, scenario.key
        assert outcome.illegible_share < 0.05, scenario.key


def test_demo_4_cross_source_discrepancy(ocr_engine, scenarios):
    scenario = scenarios[3]
    outcome = run_inspection(_uploads(scenario), ocr_engine=ocr_engine)

    assert outcome.comparison is not None, "listing comparison must run"
    assert outcome.verdict is ComplianceVerdict.REVIEW_REQUIRED

    failed = {e.rule_id for e in outcome.engine_result.failures}
    assert "LM-PC-022" in failed, "package/listing inconsistency must be flagged"

    # The listing sells at 599 against a declared MRP of 549 (Rule 18(1)).
    assert outcome.comparison.package_mrp == pytest.approx(549.0)
    assert outcome.comparison.consistency_score < 100


def test_demo_5_imported_conditional_rules(ocr_engine, scenarios):
    scenario = scenarios[4]
    outcome = run_inspection(
        _uploads(scenario), ocr_engine=ocr_engine,
        calibration=scenario_calibration(scenario),
    )

    assert outcome.classification.is_imported
    for rule_id in ("LM-PC-002", "LM-PC-003"):
        check = next(
            e for e in outcome.engine_result.evaluations if e.rule_id == rule_id
        )
        assert check.result is CR.PASS
    assert outcome.verdict is ComplianceVerdict.COMPLIANT


# --------------------------------------------------------------------------- #
# Robustness
# --------------------------------------------------------------------------- #
def test_upload_validation_rejects_non_images():
    with pytest.raises(ImageValidationError, match="not a supported image"):
        validate_upload(UploadedImage("evil.png", b"#!/bin/sh\nrm -rf /", ImageCategory.FRONT))


def test_upload_validation_rejects_empty_and_tiny_images():
    with pytest.raises(ImageValidationError, match="empty"):
        validate_upload(UploadedImage("empty.png", b"", ImageCategory.FRONT))

    import cv2
    import numpy as np

    _, tiny = cv2.imencode(".png", np.zeros((10, 10, 3), np.uint8))
    with pytest.raises(ImageValidationError, match="too small"):
        validate_upload(UploadedImage("tiny.png", tiny.tobytes(), ImageCategory.FRONT))


def test_upload_validation_rejects_oversized_files(monkeypatch):
    from metriguard.core.config import Settings

    settings = Settings(max_upload_mb=1)
    payload = b"\x89PNG\r\n\x1a\n" + b"0" * (2 * 1024 * 1024)
    with pytest.raises(ImageValidationError, match="exceeds"):
        validate_upload(
            UploadedImage("big.png", payload, ImageCategory.FRONT), settings
        )


def test_a_blank_image_degrades_gracefully(ocr_engine):
    """No text must produce a clear message, never a silent empty result."""
    import cv2
    import numpy as np

    _, blank = cv2.imencode(".png", np.full((600, 800, 3), 255, np.uint8))
    outcome = run_inspection(
        [UploadedImage("blank.png", blank.tobytes(), ImageCategory.FRONT)],
        ocr_engine=ocr_engine,
    )

    assert outcome.warnings, "the user must be told nothing was recognised"
    assert any("No text could be recognised" in w for w in outcome.warnings)
    assert outcome.readability.score == 0.0
    # The engine still runs and refuses to invent a verdict.
    assert outcome.verdict is not ComplianceVerdict.COMPLIANT


def test_no_images_is_handled(ocr_engine):
    outcome = run_inspection([], ocr_engine=ocr_engine)
    assert outcome.warnings
    assert outcome.pages == []


def test_pipeline_never_raises_on_a_corrupt_image(ocr_engine):
    """One bad image must not abort an inspection containing good ones."""
    import cv2
    import numpy as np

    _, good = cv2.imencode(".png", np.full((400, 600, 3), 200, np.uint8))
    uploads = [
        UploadedImage("good.png", good.tobytes(), ImageCategory.FRONT),
        UploadedImage("corrupt.png", b"\x89PNG\r\n\x1a\ngarbage", ImageCategory.BACK),
    ]
    outcome = run_inspection(uploads, ocr_engine=ocr_engine)

    assert len(outcome.pages) == 1
    assert any("could not be processed" in w for w in outcome.warnings)


def test_product_identity_is_reused_across_inspections(ocr_engine, scenarios):
    """Repeat inspections of the same product must accumulate history."""
    scenario = scenarios[0]

    first = run_inspection(
        _uploads(scenario), ocr_engine=ocr_engine,
        calibration=scenario_calibration(scenario),
    )
    id_a, _ = persist_inspection(first, user_id=None, username="pytest", is_demo=True)

    second = run_inspection(
        _uploads(scenario), ocr_engine=ocr_engine,
        calibration=scenario_calibration(scenario),
    )
    id_b, _ = persist_inspection(second, user_id=None, username="pytest", is_demo=True)

    with session_scope() as session:
        a = session.get(Inspection, id_a)
        b = session.get(Inspection, id_b)
        assert a.product_id is not None
        assert a.product_id == b.product_id, "same product must map to one identity"


def test_custom_ml_field_retriever_runs_offline(ocr_engine, scenarios):
    """The custom ML field retriever runs locally with no API key."""
    outcome = run_inspection(
        _uploads(scenarios[0]), ocr_engine=ocr_engine, use_llm=True
    )
    assert outcome.llm.used is True
    assert outcome.llm.provider == "custom_ml"
    assert outcome.extraction.fields
    assert outcome.engine_result.evaluations
    assert outcome.engine_result.errors == []


def test_custom_ml_field_retriever_handles_empty_text():
    """Calling the assist with empty OCR text surfaces an explanation rather than failing."""
    from metriguard.interpretation.extractor import ExtractionResult
    from metriguard.interpretation.llm import apply_llm_assist

    result = apply_llm_assist(ExtractionResult(), "   ")
    assert result.used is False
    assert "no ocr text" in result.error.lower()


def test_llm_assist_rejects_values_absent_from_the_ocr_text():
    """The anti-hallucination guard: a proposal must be grounded in the OCR."""
    from metriguard.core.config import Settings
    from metriguard.core.enums import DeclarationField as DF
    from metriguard.interpretation.extractor import ExtractionResult
    from metriguard.interpretation.llm import apply_llm_assist

    class FakeProvider:
        def propose(self, ocr_text):
            return {
                # Present in the OCR text - should be accepted.
                DF.NET_QUANTITY.value: "500 g",
                # Absent from the OCR text - must be rejected.
                DF.MANUFACTURER_NAME.value: "Entirely Invented Foods Pvt Ltd",
            }

    settings = Settings(provider="gemini", gemini_api_key="test-key", model="fake")
    extraction = ExtractionResult()

    outcome = apply_llm_assist(
        extraction, "Net Quantity: 500 g\nMRP Rs. 249.00",
        settings=settings, provider=FakeProvider(),
    )

    assert outcome.used is True
    assert extraction.value_of(DF.NET_QUANTITY) == "500 g"
    assert not extraction.has(DF.MANUFACTURER_NAME), "ungrounded value must be dropped"


def test_llm_assist_never_overwrites_deterministic_extraction(ocr_engine, scenarios):
    from metriguard.core.config import Settings
    from metriguard.core.enums import DeclarationField as DF, ExtractionSource
    from metriguard.interpretation.extractor import extract_declarations, PageOcr
    from metriguard.interpretation.llm import apply_llm_assist
    from metriguard.perception.preprocessing import preprocess
    from metriguard.vision.annotate import decode_image

    scenario = scenarios[0]
    image = decode_image(scenario.images[0][2])
    boxes = ocr_engine.run(preprocess(image).processed, 0.3).boxes
    pages = [PageOcr("front", "FRONT", boxes)]

    extraction = extract_declarations(pages)
    original_mrp = extraction.value_of(DF.RETAIL_SALE_PRICE)
    assert original_mrp

    class Meddler:
        def propose(self, ocr_text):
            return {DF.RETAIL_SALE_PRICE.value: "₹1.00"}

    apply_llm_assist(
        extraction, pages[0].text,
        settings=Settings(provider="gemini", gemini_api_key="k", model="fake"),
        provider=Meddler(),
    )

    assert extraction.value_of(DF.RETAIL_SALE_PRICE) == original_mrp
    assert extraction.get(DF.RETAIL_SALE_PRICE).source is ExtractionSource.REGEX
