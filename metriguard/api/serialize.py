"""Serialise persisted inspections for the web client.

Every inspection the web client shows is read back from the database, so a
freshly analysed inspection and one opened from the archive render
identically. :func:`outcome_from_db` rebuilds just enough of an in-memory
``InspectionOutcome`` for the Fix-it simulator to re-score any inspection.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from ..compliance.context import CheckOutcome
from ..compliance.engine import RuleEvaluation, get_rule
from ..core.database import session_scope
from ..core.enums import (
    Applicability, CheckResult, ComplianceVerdict, DeclarationField, ImageCategory,
    ProductCategory, Severity, ViolationStatus,
)
from ..core.models import (
    ComplianceCheck, Declaration, Inspection, InspectionImage, OcrResult, Report,
    Violation,
)
from .util import iso

_MAGIC = (
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"BM", "image/bmp"),
    (b"RIFF", "image/webp"),
)


def sniff_mime(data: bytes | None) -> str:
    for magic, mime in _MAGIC:
        if data and data.startswith(magic):
            return mime
    return "application/octet-stream"


def _label(enum_cls, value: str) -> str:
    try:
        return enum_cls(value).label
    except ValueError:
        return (value or "").replace("_", " ").title()


def field_label(value: str) -> str:
    return _label(DeclarationField, value) if value else ""


def rule_brief(rule_id: str) -> dict:
    rule = get_rule(rule_id) or {}
    return {
        "rule_id": rule_id,
        "title": rule.get("title", rule_id),
        "category": rule.get("category", ""),
        "legal_reference": rule.get("legal_reference", ""),
        "severity": rule.get("severity", ""),
        "requirement": rule.get("requirement", ""),
        "applicability": rule.get("applicability", ""),
        "recommended_action": rule.get("recommended_action", ""),
    }


def inspection_summary(insp: Inspection) -> dict:
    product = insp.product
    name = ""
    if product:
        name = f"{product.brand_name or ''} {product.generic_name or ''}".strip()
    return {
        "id": insp.id,
        "reference": insp.reference,
        "created_at": iso(insp.created_at),
        "status": insp.status,
        "verdict": insp.verdict,
        "verdict_label": _label(ComplianceVerdict, insp.verdict),
        "score": round(float(insp.compliance_score or 0), 1),
        "product": name or "Unidentified product",
        "manufacturer": product.manufacturer if product else "",
        "product_id": insp.product_id,
        "category": insp.product_category,
        "category_label": _label(ProductCategory, insp.product_category),
        "location": insp.location or "",
        "inspector": insp.inspector.full_name if insp.inspector else "",
        "is_demo": bool(insp.is_demo),
    }


def inspection_detail(inspection_id: int) -> dict | None:
    with session_scope() as session:
        insp = session.execute(
            select(Inspection)
            .where(Inspection.id == inspection_id)
            .options(selectinload(Inspection.product), selectinload(Inspection.inspector))
        ).scalar_one_or_none()
        if insp is None:
            return None

        meta = insp.analysis_meta or {}
        raw_by_key = {p.get("image_key"): p for p in meta.get("pages", [])}

        images = list(session.execute(
            select(InspectionImage).where(InspectionImage.inspection_id == inspection_id)
            .order_by(InspectionImage.id)
        ).scalars())
        image_out = []
        for img in images:
            ocr_rows = list(session.execute(
                select(OcrResult).where(OcrResult.image_id == img.id)
                .order_by(OcrResult.line_index)
            ).scalars())
            page_meta = raw_by_key.get(img.image_key, {})
            raw_lines = page_meta.get("raw_lines", {})
            image_out.append({
                "id": img.id,
                "key": img.image_key,
                "category": img.category,
                "category_label": _label(ImageCategory, img.category),
                "filename": img.filename,
                "width": img.width,
                "height": img.height,
                "quality": {
                    "score": round(float(img.quality_score or 0), 1),
                    "blur": round(float(img.blur_score or 0), 1),
                    "contrast": round(float(img.contrast_score or 0), 1),
                    "brightness": round(float(img.brightness_score or 0), 1),
                    "skew": round(float(img.skew_angle or 0), 2),
                },
                "plausibility": page_meta.get("plausibility"),
                "panel": page_meta.get("panel"),
                "has_processed": img.processed_data is not None,
                "ocr": [
                    {
                        "index": r.line_index,
                        "text": r.text,
                        "raw_text": raw_lines.get(str(r.line_index), ""),
                        "confidence": round(float(r.confidence or 0), 3),
                        "bbox": [r.x1, r.y1, r.x2, r.y2],
                        "char_height_px": round(float(r.char_height_px or 0), 1),
                    }
                    for r in ocr_rows
                ],
            })

        decls = list(session.execute(
            select(Declaration).where(Declaration.inspection_id == inspection_id)
        ).scalars())
        order = {f.value: i for i, f in enumerate(DeclarationField)}
        decls.sort(key=lambda d: order.get(d.field, 99))
        decl_out = [
            {
                "field": d.field,
                "label": field_label(d.field),
                "value": d.value,
                "confidence": round(float(d.confidence or 0), 3),
                "source": d.source,
                "raw_text": d.raw_text,
                "image_id": d.source_image_id,
                "present": bool(d.is_present),
            }
            for d in decls
        ]

        checks = list(session.execute(
            select(ComplianceCheck).where(ComplianceCheck.inspection_id == inspection_id)
            .order_by(ComplianceCheck.rule_id)
        ).scalars())
        check_out = []
        for c in checks:
            brief = rule_brief(c.rule_id)
            check_out.append({
                **brief,
                "id": c.id,
                "applicability_mode": c.applicability,
                "result": c.result,
                "field": c.field,
                "field_label": field_label(c.field),
                "expected": c.expected,
                "detected": c.detected,
                "reason": c.reason,
                "confidence": round(float(c.confidence or 0), 3),
            })

        violations = list(session.execute(
            select(Violation).where(Violation.inspection_id == inspection_id)
            .options(selectinload(Violation.evidence), selectinload(Violation.decisions))
            .order_by(Violation.id)
        ).scalars())
        sev_rank = {s.value: s.rank for s in Severity}
        violations.sort(key=lambda v: (sev_rank.get(v.severity, 9), v.id))
        viol_out = [violation_dict(v) for v in violations]

        reports = list(session.execute(
            select(Report).where(Report.inspection_id == inspection_id)
            .order_by(Report.created_at.desc())
        ).scalars())

        counts = {
            "pass": sum(1 for c in checks if c.result == CheckResult.PASS.value),
            "fail": sum(1 for c in checks if c.result == CheckResult.FAIL.value),
            "review": sum(1 for c in checks if c.result == CheckResult.REQUIRES_HUMAN_REVIEW.value),
            "warning": sum(1 for c in checks if c.result == CheckResult.WARNING.value),
            "na": sum(1 for c in checks if c.result == CheckResult.NOT_APPLICABLE.value),
        }

        product = insp.product
        return {
            **inspection_summary(insp),
            "remarks": insp.remarks or "",
            "ruleset_version": insp.ruleset_version,
            "ocr_engine": insp.ocr_engine,
            "llm_assisted": bool(insp.llm_assisted),
            "processing_ms": insp.processing_ms,
            "inspector_id": insp.inspector_id,
            "category_confidence": round(float(insp.category_confidence or 0), 3),
            "is_imported": bool(insp.is_imported),
            "demo_scenario": insp.demo_scenario or "",
            "scores": {
                "overall": round(float(insp.compliance_score or 0), 1),
                "completeness": round(float(insp.completeness_score or 0), 1),
                "content": round(float(insp.content_score or 0), 1),
                "readability": round(float(insp.readability_score or 0), 1),
                "consistency": round(float(insp.consistency_score or 0), 1),
            },
            "product_detail": {
                "brand": product.brand_name if product else "",
                "generic": product.generic_name if product else "",
                "manufacturer": product.manufacturer if product else "",
                "net_quantity": product.net_quantity if product else "",
                "country_of_origin": product.country_of_origin if product else "",
            },
            "counts": counts,
            "meta": {
                "reliability": meta.get("reliability"),
                "reliability_gate_tripped": bool(meta.get("reliability_gate_tripped")),
                "illegible_share": meta.get("illegible_share"),
                "partial_illegibility": bool(meta.get("partial_illegibility")),
                "corrections": meta.get("corrections", []),
                "warnings": meta.get("warnings", []),
                "rationale": meta.get("rationale", []),
                "comparison": meta.get("comparison"),
                "classification": meta.get("classification"),
            },
            "images": image_out,
            "declarations": decl_out,
            "checks": check_out,
            "violations": viol_out,
            "reports": [report_dict(r) for r in reports],
        }


def violation_dict(v: Violation, *, with_inspection: bool = False) -> dict:
    brief = rule_brief(v.rule_id)
    out = {
        "id": v.id,
        "ref": v.violation_ref,
        "inspection_id": v.inspection_id,
        "rule_id": v.rule_id,
        "title": brief["title"],
        "category": brief["category"],
        "requirement": brief["requirement"],
        "severity": v.severity,
        "status": v.status,
        "status_label": _label(ViolationStatus, v.status),
        "field": v.field,
        "field_label": field_label(v.field),
        "expected": v.expected,
        "detected": v.detected,
        "reason": v.reason,
        "confidence": round(float(v.confidence or 0), 3),
        "legal_reference": v.legal_reference,
        "recommended_action": v.recommended_action,
        "created_at": iso(v.created_at),
        "evidence": [
            {
                "id": e.id,
                "caption": e.caption,
                "snippet": e.snippet,
                "image_id": e.image_id,
                "bbox": [e.x1, e.y1, e.x2, e.y2],
                "has_crop": e.crop_data is not None,
                "user_supplied": bool(e.is_user_supplied),
            }
            for e in v.evidence
        ],
        "decisions": [
            {
                "id": d.id,
                "decision": d.decision,
                "comment": d.comment,
                "reviewer": d.reviewer_name,
                "created_at": iso(d.created_at),
            }
            for d in sorted(v.decisions, key=lambda d: d.created_at, reverse=True)
        ],
    }
    if with_inspection and v.inspection is not None:
        out["inspection"] = inspection_summary(v.inspection)
    return out


def report_dict(r: Report) -> dict:
    return {
        "id": r.id,
        "ref": r.report_ref,
        "fmt": r.fmt,
        "filename": r.filename,
        "size_bytes": r.size_bytes,
        "generated_by": r.generated_by,
        "created_at": iso(r.created_at),
        "inspection_id": r.inspection_id,
    }


# --------------------------------------------------------------------------- #
# Outcome reconstruction for the Fix-it simulator
# --------------------------------------------------------------------------- #
@dataclass
class _Extraction:
    values: dict[str, str] = field(default_factory=dict)

    def value_of(self, f: DeclarationField) -> str:
        return self.values.get(f.value, "")


@dataclass
class _Engine:
    evaluations: list[RuleEvaluation]

    @property
    def findings(self) -> list[RuleEvaluation]:
        items = [e for e in self.evaluations if e.outcome.is_violation]
        return sorted(items, key=lambda e: (e.severity.rank, 0 if e.result is CheckResult.FAIL else 1))


@dataclass
class _Obj:
    """Attribute bag standing in for readability/comparison/classification."""

    score: float = 0.0
    consistency_score: float = 0.0
    is_imported: bool = False


@dataclass
class ReconstructedOutcome:
    engine_result: _Engine
    extraction: _Extraction
    readability: _Obj
    comparison: _Obj | None
    classification: _Obj
    score: object = None


def outcome_from_db(inspection_id: int) -> ReconstructedOutcome | None:
    from ..compliance.remediation import simulate

    with session_scope() as session:
        insp = session.get(Inspection, inspection_id)
        if insp is None:
            return None
        checks = list(session.execute(
            select(ComplianceCheck).where(ComplianceCheck.inspection_id == inspection_id)
        ).scalars())
        severities = {
            v.rule_id: v.severity for v in session.execute(
                select(Violation).where(Violation.inspection_id == inspection_id)
            ).scalars()
        }
        decls = {
            d.field: d.value for d in session.execute(
                select(Declaration).where(Declaration.inspection_id == inspection_id)
            ).scalars()
        }
        meta = insp.analysis_meta or {}
        readability = float(insp.readability_score or 0)
        consistency = float(insp.consistency_score or 0)
        imported = bool(insp.is_imported)

    evaluations = []
    for c in checks:
        rule = get_rule(c.rule_id) or {"rule_id": c.rule_id, "category": ""}
        try:
            result = CheckResult(c.result)
        except ValueError:
            continue
        try:
            fld = DeclarationField(c.field) if c.field else None
        except ValueError:
            fld = None
        override = None
        if c.rule_id in severities and severities[c.rule_id] != rule.get("severity"):
            try:
                override = Severity(severities[c.rule_id])
            except ValueError:
                override = None
        try:
            applicability = Applicability(c.applicability)
        except ValueError:
            applicability = Applicability.MANDATORY
        evaluations.append(RuleEvaluation(
            rule=rule, applicability=applicability, applicability_reason="",
            outcome=CheckOutcome(
                result=result, reason=c.reason, expected=c.expected, detected=c.detected,
                confidence=float(c.confidence or 0), field=fld, severity_override=override,
            ),
        ))

    has_comparison = bool(meta.get("comparison"))
    outcome = ReconstructedOutcome(
        engine_result=_Engine(evaluations),
        extraction=_Extraction(decls),
        readability=_Obj(score=readability),
        comparison=_Obj(consistency_score=consistency) if has_comparison else None,
        classification=_Obj(is_imported=imported),
    )
    # Baseline recomputed with the same methodology the simulator uses, so the
    # projected gains are measured against a like-for-like starting point.
    outcome.score = simulate(outcome, set())
    return outcome
