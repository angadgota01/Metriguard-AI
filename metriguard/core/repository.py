"""Read queries for the dashboard, analytics and history pages.

All dashboard numbers come from here - nothing in the UI is hard-coded.
DataFrames are returned so Plotly and ``st.dataframe`` can consume them directly.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import selectinload

from ..compliance.engine import get_rule
from .database import session_scope
from .enums import CheckResult, ComplianceVerdict, Severity, ViolationStatus
from .models import (
    AuditLog, ComplianceCheck, Declaration, Evidence, Inspection,
    InspectionImage, OcrResult, Product, Report, ReviewDecision, User, Violation,
)


# --------------------------------------------------------------------------- #
# Inspections
# --------------------------------------------------------------------------- #
def inspections_df(include_demo: bool = True) -> pd.DataFrame:
    """All inspections with inspector and product joined in."""
    with session_scope() as session:
        rows = session.execute(
            select(
                Inspection.id, Inspection.reference, Inspection.created_at,
                Inspection.status, Inspection.verdict, Inspection.compliance_score,
                Inspection.completeness_score, Inspection.content_score,
                Inspection.readability_score, Inspection.consistency_score,
                Inspection.product_category, Inspection.is_imported,
                Inspection.location, Inspection.is_demo, Inspection.demo_scenario,
                Inspection.processing_ms, Inspection.product_id,
                User.full_name.label("inspector"),
                Product.brand_name, Product.generic_name, Product.manufacturer,
            )
            .join(User, Inspection.inspector_id == User.id, isouter=True)
            .join(Product, Inspection.product_id == Product.id, isouter=True)
            .order_by(Inspection.created_at.desc())
        ).all()

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    if not include_demo:
        df = df[~df["is_demo"]]
    df["created_at"] = pd.to_datetime(df["created_at"])
    df["product"] = (
        df["brand_name"].fillna("").str.strip() + " " + df["generic_name"].fillna("").str.strip()
    ).str.strip().replace("", "Unidentified product")
    return df


def violations_df(include_demo: bool = True) -> pd.DataFrame:
    """All findings, enriched with rule title and category from the ruleset."""
    with session_scope() as session:
        rows = session.execute(
            select(
                Violation.id, Violation.violation_ref, Violation.created_at,
                Violation.rule_id, Violation.severity, Violation.status,
                Violation.field, Violation.detected, Violation.reason,
                Violation.confidence, Violation.legal_reference,
                Violation.inspection_id,
                Inspection.reference.label("inspection_ref"),
                Inspection.is_demo, Inspection.product_category,
                Inspection.location,
                User.full_name.label("inspector"),
                Product.brand_name, Product.generic_name, Product.manufacturer,
            )
            .join(Inspection, Violation.inspection_id == Inspection.id)
            .join(User, Inspection.inspector_id == User.id, isouter=True)
            .join(Product, Inspection.product_id == Product.id, isouter=True)
            .order_by(Violation.created_at.desc())
        ).all()

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    if not include_demo:
        df = df[~df["is_demo"]]
    df["created_at"] = pd.to_datetime(df["created_at"])

    rule_meta = {}
    for rule_id in df["rule_id"].unique():
        rule = get_rule(rule_id) or {}
        rule_meta[rule_id] = (rule.get("title", rule_id), rule.get("category", ""))
    df["rule_title"] = df["rule_id"].map(lambda r: rule_meta.get(r, (r, ""))[0])
    df["category"] = df["rule_id"].map(lambda r: rule_meta.get(r, (r, ""))[1])
    df["product"] = (
        df["brand_name"].fillna("").str.strip() + " " + df["generic_name"].fillna("").str.strip()
    ).str.strip().replace("", "Unidentified product")
    return df


def dashboard_summary(include_demo: bool = True) -> dict:
    """Headline KPI numbers for the dashboard."""
    insp = inspections_df(include_demo)
    viol = violations_df(include_demo)

    if insp.empty:
        return {
            "total": 0, "compliant": 0, "non_compliant": 0, "review_required": 0,
            "pending_review": 0, "high_severity": 0, "total_violations": 0,
            "avg_score": 0.0, "last_7_days": 0, "products": 0,
            "confirmed": 0, "avg_processing_ms": 0,
        }

    verdicts = insp["verdict"].value_counts()
    week_ago = pd.Timestamp(datetime.now() - timedelta(days=7), tz=insp["created_at"].dt.tz)

    pending = high = confirmed = 0
    if not viol.empty:
        pending = int(
            viol["status"].isin(
                [ViolationStatus.AI_FLAGGED.value, ViolationStatus.UNDER_REVIEW.value]
            ).sum()
        )
        high = int(
            viol["severity"].isin(
                [Severity.CRITICAL.value, Severity.HIGH.value]
            ).sum()
        )
        confirmed = int((viol["status"] == ViolationStatus.CONFIRMED.value).sum())

    return {
        "total": int(len(insp)),
        "compliant": int(verdicts.get(ComplianceVerdict.COMPLIANT.value, 0)),
        "non_compliant": int(verdicts.get(ComplianceVerdict.NON_COMPLIANT.value, 0)),
        "review_required": int(verdicts.get(ComplianceVerdict.REVIEW_REQUIRED.value, 0)),
        "pending_review": pending,
        "high_severity": high,
        "confirmed": confirmed,
        "total_violations": int(len(viol)),
        "avg_score": float(insp["compliance_score"].mean()),
        "last_7_days": int((insp["created_at"] >= week_ago).sum()),
        "products": int(insp["product_id"].nunique()),
        "avg_processing_ms": int(insp["processing_ms"].mean()),
    }


def rule_pass_rates() -> pd.DataFrame:
    """Pass / fail / review counts per rule across every inspection."""
    with session_scope() as session:
        rows = session.execute(
            select(
                ComplianceCheck.rule_id, ComplianceCheck.result,
                func.count().label("count"),
            ).group_by(ComplianceCheck.rule_id, ComplianceCheck.result)
        ).all()

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    pivot = df.pivot_table(
        index="rule_id", columns="result", values="count", fill_value=0
    ).reset_index()
    for col in (r.value for r in CheckResult):
        if col not in pivot.columns:
            pivot[col] = 0

    assessed = (
        pivot[CheckResult.PASS.value]
        + pivot[CheckResult.FAIL.value]
        + pivot[CheckResult.REQUIRES_HUMAN_REVIEW.value]
    )
    pivot["assessed"] = assessed
    pivot["pass_rate"] = (
        pivot[CheckResult.PASS.value] / assessed.replace(0, pd.NA) * 100
    ).fillna(0.0).round(1)
    pivot["title"] = pivot["rule_id"].map(lambda r: (get_rule(r) or {}).get("title", r))
    pivot["category"] = pivot["rule_id"].map(lambda r: (get_rule(r) or {}).get("category", ""))
    return pivot.sort_values("pass_rate")


# --------------------------------------------------------------------------- #
# Single inspection
# --------------------------------------------------------------------------- #
def load_inspection(inspection_id: int):
    """Load one inspection with product and inspector eagerly loaded."""
    with session_scope() as session:
        return session.execute(
            select(Inspection)
            .where(Inspection.id == inspection_id)
            .options(
                selectinload(Inspection.product),
                selectinload(Inspection.inspector),
            )
        ).scalar_one_or_none()


def inspection_images(inspection_id: int) -> list[InspectionImage]:
    with session_scope() as session:
        return list(
            session.execute(
                select(InspectionImage)
                .where(InspectionImage.inspection_id == inspection_id)
                .order_by(InspectionImage.id)
            ).scalars()
        )


def image_ocr(image_id: int) -> list[OcrResult]:
    with session_scope() as session:
        return list(
            session.execute(
                select(OcrResult)
                .where(OcrResult.image_id == image_id)
                .order_by(OcrResult.line_index)
            ).scalars()
        )


def inspection_declarations(inspection_id: int) -> list[Declaration]:
    with session_scope() as session:
        return list(
            session.execute(
                select(Declaration)
                .where(Declaration.inspection_id == inspection_id)
                .order_by(Declaration.field)
            ).scalars()
        )


def inspection_checks(inspection_id: int) -> list[ComplianceCheck]:
    with session_scope() as session:
        return list(
            session.execute(
                select(ComplianceCheck)
                .where(ComplianceCheck.inspection_id == inspection_id)
                .order_by(ComplianceCheck.rule_id)
            ).scalars()
        )


def inspection_violations(inspection_id: int) -> list[Violation]:
    with session_scope() as session:
        return list(
            session.execute(
                select(Violation)
                .where(Violation.inspection_id == inspection_id)
                .options(
                    selectinload(Violation.evidence),
                    selectinload(Violation.decisions),
                )
                .order_by(Violation.id)
            ).scalars()
        )


def load_violation(violation_id: int) -> Violation | None:
    with session_scope() as session:
        return session.execute(
            select(Violation)
            .where(Violation.id == violation_id)
            .options(
                selectinload(Violation.evidence),
                selectinload(Violation.decisions),
                selectinload(Violation.inspection),
            )
        ).scalar_one_or_none()


# --------------------------------------------------------------------------- #
# Products
# --------------------------------------------------------------------------- #
def products_df() -> pd.DataFrame:
    """Products with aggregate inspection statistics."""
    with session_scope() as session:
        rows = session.execute(
            select(
                Product.id, Product.brand_name, Product.generic_name,
                Product.manufacturer, Product.category, Product.is_imported,
                Product.country_of_origin, Product.net_quantity, Product.last_mrp,
                Product.is_demo,
                func.count(Inspection.id).label("inspections"),
                func.avg(Inspection.compliance_score).label("avg_score"),
                func.max(Inspection.created_at).label("last_inspected"),
            )
            .join(Inspection, Inspection.product_id == Product.id, isouter=True)
            .group_by(Product.id)
            .order_by(func.max(Inspection.created_at).desc())
        ).all()

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["product"] = (
        df["brand_name"].fillna("").str.strip() + " " + df["generic_name"].fillna("").str.strip()
    ).str.strip().replace("", "Unidentified product")
    df["avg_score"] = df["avg_score"].astype(float).round(1)
    df["last_inspected"] = pd.to_datetime(df["last_inspected"])
    return df


def product_history(product_id: int) -> pd.DataFrame:
    """Every inspection of one product, oldest first."""
    with session_scope() as session:
        rows = session.execute(
            select(
                Inspection.id, Inspection.reference, Inspection.created_at,
                Inspection.verdict, Inspection.compliance_score,
                Inspection.completeness_score, Inspection.readability_score,
                Inspection.location, Inspection.is_demo,
                User.full_name.label("inspector"),
            )
            .join(User, Inspection.inspector_id == User.id, isouter=True)
            .where(Inspection.product_id == product_id)
            .order_by(Inspection.created_at)
        ).all()

    df = pd.DataFrame(rows)
    if not df.empty:
        df["created_at"] = pd.to_datetime(df["created_at"])
    return df


def product_violation_history(product_id: int) -> pd.DataFrame:
    with session_scope() as session:
        rows = session.execute(
            select(
                Violation.rule_id, Violation.severity, Violation.status,
                Violation.created_at, Inspection.reference.label("inspection_ref"),
            )
            .join(Inspection, Violation.inspection_id == Inspection.id)
            .where(Inspection.product_id == product_id)
            .order_by(Violation.created_at.desc())
        ).all()

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["rule_title"] = df["rule_id"].map(lambda r: (get_rule(r) or {}).get("title", r))
    df["created_at"] = pd.to_datetime(df["created_at"])
    return df


# --------------------------------------------------------------------------- #
# Reports and audit
# --------------------------------------------------------------------------- #
def reports_df() -> pd.DataFrame:
    with session_scope() as session:
        rows = session.execute(
            select(
                Report.id, Report.report_ref, Report.fmt, Report.filename,
                Report.size_bytes, Report.generated_by, Report.created_at,
                Inspection.reference.label("inspection_ref"),
                Report.inspection_id,
            )
            .join(Inspection, Report.inspection_id == Inspection.id)
            .order_by(Report.created_at.desc())
        ).all()

    df = pd.DataFrame(rows)
    if not df.empty:
        df["created_at"] = pd.to_datetime(df["created_at"])
    return df


def load_report(report_id: int) -> Report | None:
    with session_scope() as session:
        return session.get(Report, report_id)


def audit_df(limit: int = 500) -> pd.DataFrame:
    with session_scope() as session:
        rows = session.execute(
            select(
                AuditLog.created_at, AuditLog.username, AuditLog.action,
                AuditLog.entity_type, AuditLog.entity_id, AuditLog.detail,
            ).order_by(AuditLog.created_at.desc()).limit(limit)
        ).all()

    df = pd.DataFrame(rows)
    if not df.empty:
        df["created_at"] = pd.to_datetime(df["created_at"])
    return df


def users_df() -> pd.DataFrame:
    with session_scope() as session:
        rows = session.execute(
            select(
                User.id, User.username, User.full_name, User.email, User.role,
                User.designation, User.jurisdiction, User.is_active,
                User.created_at, User.last_login_at,
            ).order_by(User.id)
        ).all()
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Mutations
# --------------------------------------------------------------------------- #
def record_review_decision(
    violation_id: int,
    *,
    decision: str,
    new_status: ViolationStatus,
    reviewer_id: int | None,
    reviewer_name: str,
    comment: str = "",
) -> None:
    """Apply an inspector's decision to a finding and log it."""
    from .security import audit

    with session_scope() as session:
        violation = session.get(Violation, violation_id)
        if violation is None:
            raise ValueError(f"Finding {violation_id} was not found.")

        violation.status = new_status.value
        session.add(
            ReviewDecision(
                violation_id=violation_id,
                reviewer_id=reviewer_id,
                reviewer_name=reviewer_name,
                decision=decision,
                comment=comment,
            )
        )
        audit(
            session, action="VIOLATION_REVIEWED", username=reviewer_name,
            user_id=reviewer_id, entity_type="violation", entity_id=violation_id,
            detail=f"{violation.violation_ref} -> {new_status.value}: {comment[:200]}",
        )


def save_report(
    inspection_id: int, *, fmt: str, filename: str, data: bytes, generated_by: str
) -> int:
    """Persist a generated report and return its id."""
    from .security import audit, new_reference

    with session_scope() as session:
        report = Report(
            inspection_id=inspection_id,
            report_ref=new_reference("RPT"),
            fmt=fmt,
            filename=filename,
            size_bytes=len(data),
            generated_by=generated_by,
            file_data=data,
        )
        session.add(report)
        session.flush()
        audit(
            session, action="REPORT_GENERATED", username=generated_by,
            entity_type="report", entity_id=report.id,
            detail=f"{fmt} report {filename} ({len(data)} bytes)",
        )
        return report.id


def add_manual_evidence(
    violation_id: int, *, caption: str, data: bytes, uploaded_by: str
) -> None:
    """Attach inspector-supplied supporting evidence to a finding."""
    from .security import audit

    with session_scope() as session:
        session.add(
            Evidence(
                violation_id=violation_id,
                caption=caption or "Inspector-supplied evidence",
                crop_data=data,
                is_user_supplied=True,
            )
        )
        audit(
            session, action="EVIDENCE_ADDED", username=uploaded_by,
            entity_type="violation", entity_id=violation_id, detail=caption[:200],
        )


def delete_inspection(inspection_id: int, *, username: str) -> None:
    from .security import audit

    with session_scope() as session:
        inspection = session.get(Inspection, inspection_id)
        if inspection is None:
            return
        reference = inspection.reference
        # Violations (and their evidence) reference compliance checks, OCR
        # results and images, but are siblings of them under the inspection,
        # so the unit of work cannot order the cascade. Remove them first.
        inspection.violations.clear()  # delete-orphan removes them
        session.flush()
        session.delete(inspection)
        audit(
            session, action="INSPECTION_DELETED", username=username,
            entity_type="inspection", entity_id=inspection_id, detail=reference,
        )
