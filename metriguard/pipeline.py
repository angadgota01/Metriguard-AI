"""End-to-end inspection pipeline.

    UPLOAD → VALIDATE → PREPROCESS → OCR → QUALITY/READABILITY
          → EXTRACT → CLASSIFY → FONT/CONTRAST → APPLICABILITY
          → RULE VALIDATION → SCORE → VIOLATIONS + EVIDENCE → PERSIST

This module is deliberately UI-free so the same pipeline runs from Streamlit,
from tests and from the demo seeder.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .compliance.context import EvaluationContext, EvidenceRef
from .compliance.engine import EngineResult, RuleEvaluation, evaluate
from .compliance.scoring import ScoreBreakdown, compute_score
from .core.config import Settings, get_settings
from .core.database import session_scope
from .core.enums import (
    CheckResult, ComplianceVerdict, DeclarationField as DF, ImageCategory,
    InspectionStatus, ProductCategory, Severity, ViolationStatus,
)
from .core.models import (
    ComplianceCheck, Declaration, Evidence, Inspection, InspectionImage,
    OcrResult, Product, Violation,
)
from .core.security import audit, new_reference
from .interpretation.classifier import Classification, classify
from .interpretation.ecommerce import ListingComparison, compare_sources, extract_listing
from .interpretation.extractor import (
    ExtractionResult, PageOcr, extract_declarations, extract_missing_addresses,
    reconcile_future_mfg_date, reconcile_swapped_dates,
)
from .interpretation.llm import LlmAssistResult, apply_llm_assist
from .ml.field_retriever import apply_custom_field_retriever
from .perception.ocr_correction import correct_ocr_output, text_plausibility
from .perception.ocr_engine import OcrOutput
from .perception.preprocessing import GeometricTransform, preprocess
from .perception.quality import QualityMetrics, compute_quality, region_contrast
from .vision.annotate import crop_evidence, decode_image, encode_png, polygon_to_original_bbox
from .vision.font_analysis import (
    FontMeasurement, PackageShape, Rule7Requirement, assess_font,
    calibration_from_known_width, pdp_area_sqcm, required_height_mm,
)
from .vision.readability import ReadabilityReport, assess_readability

logger = logging.getLogger(__name__)

#: Declarations whose character height matters most under Rule 7.
KEY_FONT_FIELDS = (DF.RETAIL_SALE_PRICE, DF.NET_QUANTITY)

#: Magic bytes for the image formats accepted on upload. Extension is never
#: trusted - the content is sniffed.
_MAGIC = {
    b"\xff\xd8\xff": "image/jpeg",
    b"\x89PNG\r\n\x1a\n": "image/png",
    b"BM": "image/bmp",
}


class ImageValidationError(ValueError):
    """Raised when an upload is not a usable image."""


@dataclass
class UploadedImage:
    """One image supplied for inspection."""

    filename: str
    data: bytes
    category: ImageCategory = ImageCategory.OTHER
    image_key: str = ""

    def __post_init__(self) -> None:
        if not self.image_key:
            stem = self.filename.rsplit(".", 1)[0][:28] or "image"
            self.image_key = f"{self.category.value.lower()}_{stem}".replace(" ", "_")


@dataclass
class Calibration:
    """Optional physical reference enabling px→mm conversion (Rule 7)."""

    enabled: bool = False
    package_width_mm: float = 0.0
    shape: PackageShape = PackageShape.RECTANGULAR
    height_cm: float = 0.0
    width_cm: float = 0.0
    diameter_cm: float = 0.0
    total_surface_sqcm: float = 0.0
    is_moulded: bool = False


@dataclass
class ProcessedPage:
    """Everything computed for a single image."""

    upload: UploadedImage
    original: np.ndarray
    processed: np.ndarray
    transform: GeometricTransform
    ocr: OcrOutput
    quality: QualityMetrics
    steps: list[str] = field(default_factory=list)
    image_id: int | None = None

    @property
    def key(self) -> str:
        return self.upload.image_key


@dataclass
class InspectionOutcome:
    """Full in-memory result, sufficient to render the UI without re-querying."""

    reference: str = ""
    inspection_id: int | None = None
    pages: list[ProcessedPage] = field(default_factory=list)
    extraction: ExtractionResult = field(default_factory=ExtractionResult)
    listing: ExtractionResult | None = None
    comparison: ListingComparison | None = None
    classification: Classification | None = None
    readability: ReadabilityReport | None = None
    font_measurements: list[FontMeasurement] = field(default_factory=list)
    rule7_requirement: Rule7Requirement | None = None
    engine_result: EngineResult = field(default_factory=EngineResult)
    score: ScoreBreakdown = field(default_factory=ScoreBreakdown)
    llm: LlmAssistResult = field(default_factory=LlmAssistResult)
    processing_ms: int = 0
    ocr_engine: str = ""
    warnings: list[str] = field(default_factory=list)
    demo_scenario: str = ""
    #: Text plausibility of the package OCR (0..1) - the reliability gate input.
    reliability: float = 1.0
    #: True when the OCR was judged too unreliable to support a finding of
    #: non-compliance; failures were converted into review items.
    reliability_gate_tripped: bool = False
    #: (original, corrected) pairs from the domain OCR post-corrector.
    ocr_corrections: list[tuple[str, str]] = field(default_factory=list)
    #: Largest share of a package photograph's text that the OCR could not read
    #: (substantial lines of symbol soup, typically fine print). 0..1.
    illegible_share: float = 0.0
    #: True when part of a label was illegible, so failures were referred for
    #: review: the missing declaration may be in the unreadable part.
    partial_illegibility: bool = False

    @property
    def verdict(self) -> ComplianceVerdict:
        return self.score.verdict

    def page(self, key: str) -> ProcessedPage | None:
        return next((p for p in self.pages if p.key == key), None)


# --------------------------------------------------------------------------- #
# Upload validation
# --------------------------------------------------------------------------- #
def validate_upload(upload: UploadedImage, settings: Settings | None = None) -> str:
    """Validate size, content type and decodability. Returns the sniffed MIME.

    Uploaded bytes are only ever decoded as an image - never executed, never
    written to a path derived from the user-supplied filename.
    """
    settings = settings or get_settings()

    if not upload.data:
        raise ImageValidationError(f"'{upload.filename}' is empty.")
    if len(upload.data) > settings.max_upload_bytes:
        raise ImageValidationError(
            f"'{upload.filename}' is {len(upload.data) / 1e6:.1f} MB, which exceeds the "
            f"{settings.max_upload_mb} MB limit."
        )

    mime = next(
        (m for magic, m in _MAGIC.items() if upload.data.startswith(magic)), ""
    )
    if not mime:
        # WEBP: "RIFF" .... "WEBP"
        if upload.data[:4] == b"RIFF" and upload.data[8:12] == b"WEBP":
            mime = "image/webp"
    if not mime:
        raise ImageValidationError(
            f"'{upload.filename}' is not a supported image. Accepted formats: "
            f"{', '.join(settings.allowed_image_types).upper()}."
        )

    try:
        image = decode_image(upload.data)
    except ValueError as exc:
        raise ImageValidationError(f"'{upload.filename}' could not be decoded: {exc}") from exc

    h, w = image.shape[:2]
    if h < 80 or w < 80:
        raise ImageValidationError(
            f"'{upload.filename}' is only {w}×{h} pixels, which is too small to analyse. "
            "Upload an image of at least 80×80."
        )
    return mime


# --------------------------------------------------------------------------- #
# Stage helpers
# --------------------------------------------------------------------------- #
def _process_page(
    upload: UploadedImage, engine, settings: Settings
) -> ProcessedPage:
    image = decode_image(upload.data)
    pre = preprocess(image, max_side=settings.ocr_max_side_px)
    ocr = engine.run(pre.processed, settings.ocr_min_confidence)
    # Plausibility is measured on the engine's RAW reading, so the repair step
    # can never talk the reliability gate into trusting noise. Repair is only
    # applied to output that is already plausible text - "correcting" symbol
    # soup into keywords would manufacture evidence.
    ocr.plausibility = text_plausibility([b.text for b in ocr.boxes])
    if (
        settings.ocr_correction and ocr.boxes
        and ocr.plausibility >= settings.ocr_plausibility_min
    ):
        correct_ocr_output(ocr)
    quality = compute_quality(pre.processed, pre.skew_deg)
    return ProcessedPage(
        upload=upload, original=pre.original, processed=pre.processed,
        transform=pre.transform, ocr=ocr, quality=quality, steps=pre.steps,
    )


def _build_font_measurements(
    extraction: ExtractionResult, pages: list[ProcessedPage], calibration: Calibration
) -> tuple[list[FontMeasurement], Rule7Requirement | None, bool]:
    """Measure the key declarations against Rule 7."""
    requirement = None
    mm_per_px = None
    calibrated = False

    if calibration.enabled:
        area = pdp_area_sqcm(
            calibration.shape,
            height_cm=calibration.height_cm,
            width_cm=calibration.width_cm,
            diameter_cm=calibration.diameter_cm,
            total_surface_sqcm=calibration.total_surface_sqcm,
        )
        if area > 0:
            requirement = required_height_mm(area, moulded=calibration.is_moulded)

    measurements: list[FontMeasurement] = []
    for f in KEY_FONT_FIELDS:
        cand = extraction.get(f)
        if cand is None or cand.ref is None:
            continue
        page = next((p for p in pages if p.key == cand.ref.image_key), None)
        if page is None:
            continue
        box = next(
            (b for b in page.ocr.boxes if b.line_index == cand.ref.ocr_index), None
        )
        if box is None:
            continue

        page_mm_per_px = None
        if calibration.enabled and calibration.package_width_mm > 0:
            # Calibration is expressed against the original photograph, so
            # convert to the processed resolution the OCR box lives in.
            original_mm_per_px = calibration_from_known_width(
                page.original.shape[1], calibration.package_width_mm
            )
            if original_mm_per_px is not None and page.transform.scale > 0:
                page_mm_per_px = original_mm_per_px / page.transform.scale
                calibrated = True
                mm_per_px = page_mm_per_px

        measurements.append(
            assess_font(
                text=box.text,
                char_height_px=box.char_height_px,
                avg_char_width_px=box.avg_char_width_px,
                mm_per_px=page_mm_per_px,
                requirement=requirement if page_mm_per_px else None,
            )
        )

    return measurements, requirement, calibrated and mm_per_px is not None


def _build_contrast_map(
    extraction: ExtractionResult, pages: list[ProcessedPage]
) -> dict[str, float]:
    contrast: dict[str, float] = {}
    for f in KEY_FONT_FIELDS:
        cand = extraction.get(f)
        if cand is None or cand.ref is None:
            continue
        page = next((p for p in pages if p.key == cand.ref.image_key), None)
        if page is None:
            continue
        contrast[f.label] = round(region_contrast(page.processed, cand.ref.bbox), 1)
    return contrast


def _evidence_image(
    outcome_evidence: EvidenceRef, pages: list[ProcessedPage]
) -> tuple[bytes | None, tuple[int, int, int, int]]:
    """Render an evidence crop from the ORIGINAL photograph."""
    page = next((p for p in pages if p.key == outcome_evidence.image_key), None)
    if page is None:
        return None, (0, 0, 0, 0)

    box = next(
        (b for b in page.ocr.boxes if b.line_index == outcome_evidence.ocr_index), None
    )
    if box is None:
        return None, outcome_evidence.bbox

    original_bbox = polygon_to_original_bbox(box.polygon, page.transform)
    try:
        crop = crop_evidence(page.original, original_bbox)
        return encode_png(crop), original_bbox
    except Exception:
        logger.exception("Failed to render evidence crop")
        return None, original_bbox


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def run_inspection(
    uploads: list[UploadedImage],
    *,
    ocr_engine,
    settings: Settings | None = None,
    calibration: Calibration | None = None,
    use_llm: bool = False,
    demo_scenario: str = "",
) -> InspectionOutcome:
    """Run the full analysis pipeline in memory (no database writes)."""
    settings = settings or get_settings()
    calibration = calibration or Calibration()
    started = time.perf_counter()

    outcome = InspectionOutcome(demo_scenario=demo_scenario)

    if not uploads:
        outcome.warnings.append("No images were supplied for inspection.")
        return outcome

    seen_keys: dict[str, int] = {}
    for upload in uploads:
        base = upload.image_key
        count = seen_keys.get(base, 0) + 1
        seen_keys[base] = count
        if count > 1:
            upload.image_key = f"{base}_{count}"

    # --- Perception ------------------------------------------------------- #
    def _safe(upload):
        try:
            return _process_page(upload, ocr_engine, settings), None
        except Exception as exc:
            logger.exception("Failed to process %s", upload.filename)
            return None, f"'{upload.filename}' could not be processed: {exc}"

    if getattr(ocr_engine, "parallel_safe", False) and len(uploads) > 1:
        # Online engines are network-bound: read all photographs at once.
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(4, len(uploads))) as pool:
            results = list(pool.map(_safe, uploads))
    else:
        results = [_safe(u) for u in uploads]
    for page, warning in results:
        if page is not None:
            outcome.pages.append(page)
        if warning:
            outcome.warnings.append(warning)

    if not outcome.pages:
        outcome.warnings.append("None of the supplied images could be processed.")
        return outcome

    outcome.ocr_engine = outcome.pages[0].ocr.engine
    outcome.ocr_corrections = [
        (c.original, c.corrected) for p in outcome.pages for c in p.ocr.corrections
    ]
    for page in outcome.pages:
        if page.ocr.error:
            outcome.warnings.append(f"OCR failed on '{page.key}': {page.ocr.error}")
        elif not page.ocr.boxes:
            outcome.warnings.append(
                f"No text could be recognised in '{page.upload.filename}'. "
                f"{'; '.join(page.quality.issues) or 'Try a sharper, better-lit photograph.'}"
            )

    ocr_pages = [
        PageOcr(
            image_key=p.key, category=p.upload.category.value,
            boxes=p.ocr.boxes, image_id=p.image_id,
        )
        for p in outcome.pages
    ]

    # --- Interpretation --------------------------------------------------- #
    outcome.extraction = extract_declarations(ocr_pages)

    package_pages = [
        p for p in ocr_pages if p.category != ImageCategory.ECOMMERCE_LISTING.value
    ]
    _apply_vision_fields(outcome)
    if not any(p.ocr.fields for p in outcome.pages):
        # Local field model only for local OCR engines; online engines
        # (Gemini, Groq) supply the fields themselves.
        apply_custom_field_retriever(outcome.extraction, package_pages)

    if use_llm:
        package_text = "\n".join(p.text for p in package_pages)
        outcome.llm = apply_llm_assist(outcome.extraction, package_text, settings=settings)
        if outcome.llm.error and not outcome.llm.used:
            outcome.warnings.append(f"ML field assist unavailable: {outcome.llm.error}")

    reconcile_swapped_dates(outcome.extraction)
    reconcile_future_mfg_date(outcome.extraction, ocr_pages)
    extract_missing_addresses(ocr_pages, outcome.extraction)

    listing_pages = [
        p for p in ocr_pages if p.category == ImageCategory.ECOMMERCE_LISTING.value
    ]
    if listing_pages:
        outcome.listing = extract_listing(ocr_pages)
        outcome.comparison = compare_sources(outcome.extraction, outcome.listing)

    outcome.classification = classify(
        "\n".join(
            p.text for p in ocr_pages
            if p.category != ImageCategory.ECOMMERCE_LISTING.value
        )
    )

    # --- Vision ----------------------------------------------------------- #
    all_boxes = [b for p in outcome.pages for b in p.ocr.boxes]
    worst_quality = min(
        (p.quality for p in outcome.pages), key=lambda q: q.quality_score
    )
    outcome.readability = assess_readability(all_boxes, worst_quality)

    outcome.font_measurements, outcome.rule7_requirement, calibrated = (
        _build_font_measurements(outcome.extraction, outcome.pages, calibration)
    )
    contrast_map = _build_contrast_map(outcome.extraction, outcome.pages)

    # --- Compliance ------------------------------------------------------- #
    ctx = EvaluationContext(
        extraction=outcome.extraction,
        classification=outcome.classification,
        readability=outcome.readability,
        pages=ocr_pages,
        quality_by_image={p.key: p.quality for p in outcome.pages},
        font_measurements=outcome.font_measurements,
        rule7_requirement=outcome.rule7_requirement,
        contrast_by_field=contrast_map,
        listing=outcome.listing,
        comparison=outcome.comparison,
        is_calibrated=calibrated,
    )

    outcome.engine_result = evaluate(ctx)
    outcome.warnings.extend(outcome.engine_result.errors)

    # --- Reliability gate ------------------------------------------------- #
    outcome.reliability = _package_reliability(outcome.pages)
    outcome.illegible_share = _package_illegible_share(outcome.pages)
    if outcome.reliability < settings.ocr_plausibility_min:
        _apply_reliability_gate(outcome, settings.ocr_plausibility_min)
    elif outcome.illegible_share >= ILLEGIBLE_SHARE_MAX:
        _apply_partial_illegibility(outcome)

    outcome.score = compute_score(
        outcome.engine_result.evaluations,
        readability_score=outcome.readability.score,
        consistency_score=(
            outcome.comparison.consistency_score if outcome.comparison else None
        ),
    )

    if outcome.reliability_gate_tripped:
        outcome.score.verdict = ComplianceVerdict.INCONCLUSIVE
        outcome.score.rationale.append(
            f"Reliability gate: only {outcome.reliability:.0%} of the recognised text "
            "reads as plausible label wording, so no finding of non-compliance is "
            "asserted. Re-photograph the package and analyse again."
        )

    if outcome.partial_illegibility:
        outcome.score.rationale.append(
            f"About {outcome.illegible_share:.0%} of the label text could not be read, "
            "so failed checks were referred for review rather than asserted."
        )

    outcome.processing_ms = int((time.perf_counter() - started) * 1000)
    return outcome


def _apply_vision_fields(outcome: InspectionOutcome) -> None:
    """Fill declarations the vision model read directly (Gemini / Groq engine).

    A value is accepted only when it also appears in the model's own line
    transcription, which keeps the evidence chain to a bounding box intact
    and rejects values the model did not actually read off the label.

    Inline, labelled deterministic regex matches remain authoritative; weak
    regex guesses (adjacent multi-box joins, bare unlabelled amounts, or
    heuristics) can be refined by a grounded Vision reading.
    """
    import re

    from .core.enums import ExtractionSource
    from .interpretation import patterns as P
    from .interpretation.extractor import FieldCandidate, SourceRef
    from .interpretation.llm import _grounded_in

    def squash(s: str) -> str:
        return "".join(ch for ch in s.lower() if ch.isalnum())

    for page in outcome.pages:
        if page.upload.category is ImageCategory.ECOMMERCE_LISTING or not page.ocr.fields:
            continue
        text = page.ocr.full_text
        for key, value in page.ocr.fields.items():
            try:
                f = DF(key)
            except ValueError:
                continue
            if not _grounded_in(value, text):
                continue
            existing = outcome.extraction.get(f)
            if existing is not None:
                is_weak = (
                    existing.is_adjacent
                    or existing.source is ExtractionSource.HEURISTIC
                    or existing.confidence < 0.75
                )
                if not is_weak:
                    continue

            box = next((b for b in page.ocr.boxes if squash(value) in squash(b.text)), None)
            if box is None:
                first = squash(value.split()[0]) if value.split() else ""
                box = next((b for b in page.ocr.boxes if first and first in squash(b.text)), None)

            display_value = value
            norm_value = value.lower()
            if f in (DF.MANUFACTURE_DATE, DF.PACKING_DATE, DF.IMPORT_DATE, DF.BEST_BEFORE):
                parsed_dt, _ = P.parse_date_value(value)
                has_rel = f is DF.BEST_BEFORE and bool(
                    re.search(r"\b(?:month|months|year|years|days?)\b", value, re.IGNORECASE)
                )
                if parsed_dt is None and not has_rel:
                    continue
                if parsed_dt is not None:
                    norm_value = parsed_dt.isoformat()
            elif f is DF.RETAIL_SALE_PRICE:
                m_price = re.search(r"\d[\d,]*(?:\.\d{1,2})?", value)
                amount = P.normalize_number(m_price.group(0)) if m_price else None
                if amount is None or amount <= 0:
                    continue
                display_value = f"₹{amount:,.2f}"
                norm_value = f"{amount:.2f}"

            cand = FieldCandidate(
                value=display_value,
                normalized_value=norm_value,
                confidence=0.9,
                source=ExtractionSource.LLM_ASSIST,
                ref=SourceRef(
                    image_key=page.key, ocr_index=box.line_index, bbox=box.bbox,
                    raw_text=box.text, ocr_confidence=box.confidence,
                ) if box else None,
                note=f"Read by {page.ocr.engine} and verified against its transcription.",
            )
            outcome.extraction.fields[f] = cand
            if f is DF.RETAIL_SALE_PRICE:
                outcome.extraction.price_candidates = [
                    c for c in outcome.extraction.price_candidates
                    if not c.is_adjacent and c.normalized_value != norm_value
                ]
                outcome.extraction.price_candidates.insert(0, cand)
            elif f is DF.UNIT_SALE_PRICE:
                m_unit = re.search(r"\d[\d,]*(?:\.\d{1,2})?", value)
                unit_amt = P.normalize_number(m_unit.group(0)) if m_unit else None
                mrp_cand = outcome.extraction.fields.get(DF.RETAIL_SALE_PRICE)
                if unit_amt is not None and (not mrp_cand or mrp_cand.normalized_value != f"{unit_amt:.2f}"):
                    outcome.extraction.price_candidates = [
                        c for c in outcome.extraction.price_candidates
                        if c.normalized_value != f"{unit_amt:.2f}"
                    ]


def _package_reliability(pages: list[ProcessedPage]) -> float:
    """Character-weighted text plausibility across the package images."""
    weighted = total = 0.0
    for page in pages:
        if page.upload.category is ImageCategory.ECOMMERCE_LISTING:
            continue
        chars = float(sum(len(b.text) for b in page.ocr.boxes))
        weighted += chars * page.ocr.plausibility
        total += chars
    return round(weighted / total, 3) if total else 0.0


#: A recognised line is "illegible" when under half of it reads as plausible
#: label text and it holds at least this many non-space characters (shorter
#: fragments are usually stray marks, not unreadable declarations).
ILLEGIBLE_LINE_PLAUSIBILITY = 0.5
ILLEGIBLE_LINE_MIN_CHARS = 8
#: Share of a package photograph's text that may be illegible before failures
#: stop being asserted. Legible demo labels measure 0%; the fine-print demo 42%.
ILLEGIBLE_SHARE_MAX = 0.15


def _page_illegible_share(page: ProcessedPage) -> float:
    total = illegible = 0
    for box in page.ocr.boxes:
        chars = len(box.text)
        total += chars
        if (
            len(box.text.replace(" ", "")) >= ILLEGIBLE_LINE_MIN_CHARS
            and text_plausibility([box.text]) < ILLEGIBLE_LINE_PLAUSIBILITY
        ):
            illegible += chars
    return illegible / total if total else 0.0


def _package_illegible_share(pages: list[ProcessedPage]) -> float:
    """Worst per-photograph illegible share across the package images.

    The page-level reliability gate averages over all text, so large, clean
    headings can mask a block of unreadable fine print. This measures the
    unreadable lines directly.
    """
    shares = [
        _page_illegible_share(p) for p in pages
        if p.upload.category is not ImageCategory.ECOMMERCE_LISTING
    ]
    return round(max(shares), 2) if shares else 0.0


def _apply_partial_illegibility(outcome: InspectionOutcome) -> None:
    """Refer failures for review when part of the label could not be read.

    A declaration reported as absent, or as malformed, may simply sit in the
    unreadable lines. The readable evidence still stands, so the verdict is
    left to scoring (typically Review required) rather than Inconclusive.
    """
    outcome.partial_illegibility = True
    share = outcome.illegible_share
    for ev in outcome.engine_result.evaluations:
        if ev.outcome.result is CheckResult.FAIL:
            ev.outcome.result = CheckResult.REQUIRES_HUMAN_REVIEW
            ev.outcome.reason = (
                f"[Partly illegible label] {ev.outcome.reason} - not asserted because "
                f"about {share:.0%} of the label text could not be read; the "
                "declaration may be in the unreadable part. Verify on the package."
            )
            ev.outcome.details = {
                **(ev.outcome.details or {}),
                "partial_illegibility": True,
                "illegible_share": share,
            }
    outcome.warnings.append(
        f"Part of the label could not be read: about {share:.0%} of the recognised "
        "text is illegible, usually small or faded print. Failed checks were referred "
        "for review. Photograph the fine print close up and analyse again."
    )


def _apply_reliability_gate(outcome: InspectionOutcome, threshold: float) -> None:
    """Downgrade every FAIL to a review item when the OCR cannot be trusted.

    An absent declaration on an unreadable photo is not evidence that the
    declaration is absent from the package. Asserting it would be a false
    accusation, so the finding becomes a question for the inspector instead.
    """
    outcome.reliability_gate_tripped = True
    for ev in outcome.engine_result.evaluations:
        if ev.outcome.result is CheckResult.FAIL:
            ev.outcome.result = CheckResult.REQUIRES_HUMAN_REVIEW
            ev.outcome.reason = (
                f"[Reliability gate] {ev.outcome.reason} - not asserted because the "
                f"OCR text plausibility ({outcome.reliability:.0%}) is below the "
                f"{threshold:.0%} reliability threshold."
            )
            ev.outcome.details = {
                **(ev.outcome.details or {}),
                "reliability_gate": True,
                "text_plausibility": outcome.reliability,
            }
    outcome.warnings.append(
        f"Low OCR reliability: only {outcome.reliability:.0%} of the recognised text "
        "reads as plausible label wording. Findings have been referred for human "
        "review rather than asserted. Re-photograph the declaration panel square-on, "
        "in even light, filling the frame."
    )


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def persist_inspection(
    outcome: InspectionOutcome,
    *,
    user_id: int | None,
    username: str,
    location: str = "",
    remarks: str = "",
    is_demo: bool = False,
) -> tuple[int, str]:
    """Write a completed inspection to the database. Returns (id, reference)."""
    reference = outcome.reference or new_reference("INS")

    with session_scope() as session:
        product = _upsert_product(session, outcome, is_demo=is_demo)

        inspection = Inspection(
            reference=reference,
            product_id=product.id if product else None,
            inspector_id=user_id,
            status=InspectionStatus.ANALYZED.value,
            verdict=outcome.score.verdict.value,
            compliance_score=outcome.score.overall,
            completeness_score=outcome.score.completeness,
            content_score=outcome.score.content,
            readability_score=outcome.score.readability,
            consistency_score=outcome.score.consistency,
            product_category=(
                outcome.classification.category.value
                if outcome.classification else ProductCategory.UNKNOWN.value
            ),
            category_confidence=(
                outcome.classification.confidence if outcome.classification else 0.0
            ),
            is_imported=bool(outcome.classification and outcome.classification.is_imported),
            location=location,
            remarks=remarks,
            ruleset_version=outcome.engine_result.ruleset_version,
            ocr_engine=outcome.ocr_engine,
            llm_assisted=outcome.llm.used,
            processing_ms=outcome.processing_ms,
            is_demo=is_demo,
            demo_scenario=outcome.demo_scenario,
            analysis_meta=analysis_meta(outcome),
        )
        session.add(inspection)
        session.flush()

        image_rows = _persist_images(session, inspection.id, outcome)
        _persist_declarations(session, inspection.id, outcome, image_rows)
        check_rows = _persist_checks(session, inspection.id, outcome)
        _persist_violations(session, inspection.id, outcome, check_rows, image_rows)

        audit(
            session, action="INSPECTION_CREATED", username=username, user_id=user_id,
            entity_type="inspection", entity_id=inspection.id,
            detail=(
                f"{reference}: verdict={outcome.score.verdict.value} "
                f"score={outcome.score.overall} "
                f"findings={len(outcome.engine_result.findings)} "
                f"engine={outcome.ocr_engine} llm={outcome.llm.used}"
            ),
        )
        inspection_id = inspection.id

    outcome.reference = reference
    outcome.inspection_id = inspection_id
    return inspection_id, reference


def analysis_meta(outcome: InspectionOutcome) -> dict:
    """JSON-safe diagnostics persisted alongside an inspection."""
    from .dataset.off_dataset import classify_panel

    pages = []
    for page in outcome.pages:
        pages.append({
            "image_key": page.key,
            "plausibility": round(float(page.ocr.plausibility), 3),
            "panel": classify_panel(page.ocr.full_text, page.ocr.plausibility),
            # Raw (pre-repair) reading of each repaired OCR line, for audit.
            "raw_lines": {
                str(b.line_index): b.raw_text for b in page.ocr.boxes if b.was_corrected
            },
        })
    comparison = None
    if outcome.comparison is not None:
        comp = outcome.comparison
        comparison = {
            "consistency_score": round(float(comp.consistency_score), 1),
            "price_exceeds_mrp": bool(comp.price_exceeds_mrp),
            "package_mrp": comp.package_mrp,
            "listing_mrp": comp.listing_mrp,
            "listing_selling_price": comp.listing_selling_price,
            "notes": list(comp.notes),
            "rows": [
                {
                    "field": c.field.value,
                    "package": c.package_value,
                    "listing": c.listing_value,
                    "result": c.result,
                    "similarity": round(float(c.similarity), 3),
                    "detail": c.detail,
                }
                for c in comp.comparisons
            ],
        }
    cls = outcome.classification
    return {
        "reliability": round(float(outcome.reliability), 3),
        "reliability_gate_tripped": bool(outcome.reliability_gate_tripped),
        "illegible_share": float(outcome.illegible_share),
        "partial_illegibility": bool(outcome.partial_illegibility),
        "corrections": [list(pair) for pair in outcome.ocr_corrections],
        "warnings": list(outcome.warnings),
        "rationale": list(outcome.score.rationale),
        "penalty_applied": float(outcome.score.penalty_applied),
        "pages": pages,
        "comparison": comparison,
        "classification": (
            {
                "category": cls.category.value,
                "confidence": round(float(cls.confidence), 3),
                "is_imported": bool(cls.is_imported),
                "import_evidence": list(cls.import_evidence),
                "matched_terms": list(cls.matched_terms)[:12],
            }
            if cls else None
        ),
    }


def _upsert_product(
    session, outcome: InspectionOutcome, *, is_demo: bool
) -> Product | None:
    """Find or create the product identity so history accumulates across visits."""
    from sqlalchemy import select as sa_select

    ext = outcome.extraction
    brand = ext.value_of(DF.BRAND_NAME).strip()
    generic = ext.value_of(DF.GENERIC_NAME).strip()
    manufacturer = ext.value_of(DF.MANUFACTURER_NAME).strip()

    key_source = "|".join(
        s.lower() for s in (brand, generic, manufacturer, ext.value_of(DF.NET_QUANTITY)) if s
    )
    if not key_source:
        return None
    product_key = hashlib.sha256(key_source.encode("utf-8")).hexdigest()[:24]

    product = session.execute(
        sa_select(Product).where(Product.product_key == product_key)
    ).scalar_one_or_none()

    mrp = None
    try:
        from .interpretation.patterns import normalize_number

        mrp = normalize_number(ext.value_of(DF.RETAIL_SALE_PRICE))
    except Exception:
        pass

    if product is None:
        product = Product(
            product_key=product_key, brand_name=brand, generic_name=generic,
            manufacturer=manufacturer,
            category=(
                outcome.classification.category.value
                if outcome.classification else ProductCategory.UNKNOWN.value
            ),
            is_imported=bool(outcome.classification and outcome.classification.is_imported),
            country_of_origin=ext.value_of(DF.COUNTRY_OF_ORIGIN),
            net_quantity=ext.value_of(DF.NET_QUANTITY),
            last_mrp=mrp, is_demo=is_demo,
        )
        session.add(product)
    else:
        product.last_mrp = mrp if mrp is not None else product.last_mrp
        product.net_quantity = ext.value_of(DF.NET_QUANTITY) or product.net_quantity
    session.flush()
    return product


def _persist_images(session, inspection_id: int, outcome: InspectionOutcome) -> dict:
    rows: dict[str, InspectionImage] = {}
    for page in outcome.pages:
        row = InspectionImage(
            inspection_id=inspection_id,
            image_key=page.key,
            category=page.upload.category.value,
            filename=page.upload.filename,
            mime_type="image/png",
            width=int(page.original.shape[1]),
            height=int(page.original.shape[0]),
            size_bytes=len(page.upload.data),
            sha256=hashlib.sha256(page.upload.data).hexdigest(),
            image_data=page.upload.data,
            processed_data=encode_png(page.processed),
            blur_score=page.quality.blur_score,
            contrast_score=page.quality.contrast_score,
            brightness_score=page.quality.brightness_score,
            skew_angle=page.quality.skew_deg,
            quality_score=page.quality.quality_score,
        )
        session.add(row)
        session.flush()
        rows[page.key] = row
        page.image_id = row.id

        for box in page.ocr.boxes:
            x1, y1, x2, y2 = polygon_to_original_bbox(box.polygon, page.transform)
            session.add(
                OcrResult(
                    image_id=row.id, line_index=box.line_index, text=box.text,
                    confidence=box.confidence, x1=x1, y1=y1, x2=x2, y2=y2,
                    polygon=box.polygon, char_height_px=box.char_height_px,
                    engine=page.ocr.engine,
                )
            )
    session.flush()
    return rows


def _persist_declarations(session, inspection_id: int, outcome, image_rows) -> None:
    for f, cand in outcome.extraction.fields.items():
        image_row = image_rows.get(cand.ref.image_key) if cand.ref else None
        session.add(
            Declaration(
                inspection_id=inspection_id, field=f.value, value=cand.value,
                normalized_value=cand.normalized_value, confidence=cand.confidence,
                source=cand.source.value,
                source_image_id=image_row.id if image_row else None,
                raw_text=cand.ref.raw_text if cand.ref else "",
                is_present=bool(cand.value.strip()),
            )
        )
    session.flush()


def _persist_checks(session, inspection_id: int, outcome) -> dict:
    rows: dict[str, ComplianceCheck] = {}
    for ev in outcome.engine_result.evaluations:
        row = ComplianceCheck(
            inspection_id=inspection_id, rule_id=ev.rule_id,
            applicability=ev.applicability.value, result=ev.result.value,
            field=ev.outcome.field.value if ev.outcome.field else "",
            expected=ev.outcome.expected, detected=ev.outcome.detected,
            reason=ev.outcome.reason, confidence=ev.outcome.confidence,
            details=ev.outcome.details or None,
        )
        session.add(row)
        session.flush()
        rows[ev.rule_id] = row
    return rows


def _persist_violations(session, inspection_id, outcome, check_rows, image_rows) -> None:
    for ev in outcome.engine_result.findings:
        status = (
            ViolationStatus.REQUIRES_FIELD_VERIFICATION
            if ev.result is CheckResult.REQUIRES_HUMAN_REVIEW
            else ViolationStatus.AI_FLAGGED
        )
        check_row = check_rows.get(ev.rule_id)
        violation = Violation(
            violation_ref=new_reference("VIO"),
            inspection_id=inspection_id,
            check_id=check_row.id if check_row else None,
            rule_id=ev.rule_id,
            severity=ev.severity.value,
            field=ev.outcome.field.value if ev.outcome.field else "",
            expected=ev.outcome.expected,
            detected=ev.outcome.detected,
            reason=ev.outcome.reason,
            confidence=ev.outcome.confidence,
            status=status.value,
            legal_reference=ev.legal_reference,
            recommended_action=ev.rule.get("recommended_action", ""),
        )
        session.add(violation)
        session.flush()

        refs = ev.outcome.evidence
        if refs:
            for ref in refs:
                crop_bytes, bbox = _evidence_image(ref, outcome.pages)
                image_row = image_rows.get(ref.image_key)
                session.add(
                    Evidence(
                        violation_id=violation.id,
                        image_id=image_row.id if image_row else None,
                        caption=ref.caption or ev.title,
                        snippet=ref.snippet,
                        x1=bbox[0], y1=bbox[1], x2=bbox[2], y2=bbox[3],
                        crop_data=crop_bytes,
                    )
                )
        else:
            _attach_absence_evidence(session, violation, ev, outcome, image_rows)
    session.flush()


def _attach_absence_evidence(session, violation, ev, outcome, image_rows) -> None:
    """Record the panel a missing declaration should have appeared on.

    A declaration that is absent has no region to crop, but the inspector still
    needs to see *where* it was looked for. Showing the examined panel makes the
    evidence chain complete for missing-declaration findings too.
    """
    page = next(
        (p for p in outcome.pages if p.upload.category is ImageCategory.FRONT),
        outcome.pages[0] if outcome.pages else None,
    )
    if page is None:
        return

    image_row = image_rows.get(page.key)
    try:
        crop_bytes = encode_png(page.original)
    except Exception:
        logger.exception("Failed to encode absence evidence")
        crop_bytes = None

    session.add(
        Evidence(
            violation_id=violation.id,
            image_id=image_row.id if image_row else None,
            caption=(
                f"No matching declaration was located on '{page.upload.filename}'. "
                "Panel examined in full."
            ),
            snippet=page.ocr.full_text[:600],
            x1=0, y1=0,
            x2=int(page.original.shape[1]), y2=int(page.original.shape[0]),
            crop_data=crop_bytes,
        )
    )
