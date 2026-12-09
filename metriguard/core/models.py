"""SQLAlchemy ORM models.

Design notes
------------
* SQLite is the default so the app runs with zero infrastructure, but every
  column type used here is portable to PostgreSQL (see ``docs/DATABASE.md``).
* Image bytes live in ``inspection_images.image_data`` as a BLOB rather than on
  the filesystem. On Streamlit Community Cloud the container filesystem is
  ephemeral and loose files desynchronise from database rows after a restart;
  keeping everything in one SQLite file makes the store self-contained and
  trivially backup-able.
* Enum columns are stored as plain strings (``native_enum=False``) so that
  adding a new member never requires a migration.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    JSON, Boolean, DateTime, Float, ForeignKey, Integer, LargeBinary,
    String, Text, func,
)
from sqlalchemy.orm import (
    DeclarativeBase, Mapped, mapped_column, relationship,
)

from .enums import (
    Applicability, CheckResult, ComplianceVerdict, DeclarationField,
    ExtractionSource, ImageCategory, InspectionStatus, ProductCategory,
    Role, Severity, ViolationStatus,
)


def utcnow() -> datetime:
    """Timezone-aware UTC timestamp (``datetime.utcnow`` is deprecated in 3.12+)."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now()
    )


# --------------------------------------------------------------------------- #
# 1. Users
# --------------------------------------------------------------------------- #
class User(Base, TimestampMixin):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(128))
    email: Mapped[str] = mapped_column(String(160), default="")
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(32), default=Role.INSPECTOR.value)
    designation: Mapped[str] = mapped_column(String(128), default="")
    jurisdiction: Mapped[str] = mapped_column(String(128), default="")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    inspections: Mapped[list["Inspection"]] = relationship(back_populates="inspector")

    @property
    def role_enum(self) -> Role:
        try:
            return Role(self.role)
        except ValueError:
            return Role.VIEWER


# --------------------------------------------------------------------------- #
# 2. Products
# --------------------------------------------------------------------------- #
class Product(Base, TimestampMixin):
    """A product identity, so repeat inspections can be tracked over time."""

    __tablename__ = "products"

    id: Mapped[int] = mapped_column(primary_key=True)
    product_key: Mapped[str] = mapped_column(String(200), index=True)
    brand_name: Mapped[str] = mapped_column(String(160), default="")
    generic_name: Mapped[str] = mapped_column(String(200), default="")
    manufacturer: Mapped[str] = mapped_column(String(200), default="")
    category: Mapped[str] = mapped_column(String(32), default=ProductCategory.UNKNOWN.value)
    is_imported: Mapped[bool] = mapped_column(Boolean, default=False)
    country_of_origin: Mapped[str] = mapped_column(String(96), default="")
    net_quantity: Mapped[str] = mapped_column(String(64), default="")
    last_mrp: Mapped[float | None] = mapped_column(Float)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False)

    inspections: Mapped[list["Inspection"]] = relationship(
        back_populates="product", cascade="all, delete-orphan"
    )

    @property
    def display_name(self) -> str:
        parts = [p for p in (self.brand_name, self.generic_name) if p]
        return " – ".join(parts) or self.product_key


# --------------------------------------------------------------------------- #
# 3. Inspections
# --------------------------------------------------------------------------- #
class Inspection(Base, TimestampMixin):
    __tablename__ = "inspections"

    id: Mapped[int] = mapped_column(primary_key=True)
    reference: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    product_id: Mapped[int | None] = mapped_column(ForeignKey("products.id"))
    inspector_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))

    status: Mapped[str] = mapped_column(String(32), default=InspectionStatus.DRAFT.value)
    verdict: Mapped[str] = mapped_column(String(32), default=ComplianceVerdict.INCONCLUSIVE.value)

    compliance_score: Mapped[float] = mapped_column(Float, default=0.0)
    completeness_score: Mapped[float] = mapped_column(Float, default=0.0)
    content_score: Mapped[float] = mapped_column(Float, default=0.0)
    readability_score: Mapped[float] = mapped_column(Float, default=0.0)
    consistency_score: Mapped[float] = mapped_column(Float, default=0.0)

    product_category: Mapped[str] = mapped_column(String(32), default=ProductCategory.UNKNOWN.value)
    category_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    is_imported: Mapped[bool] = mapped_column(Boolean, default=False)

    location: Mapped[str] = mapped_column(String(200), default="")
    remarks: Mapped[str] = mapped_column(Text, default="")
    ruleset_version: Mapped[str] = mapped_column(String(48), default="")
    ocr_engine: Mapped[str] = mapped_column(String(48), default="")
    llm_assisted: Mapped[bool] = mapped_column(Boolean, default=False)
    processing_ms: Mapped[int] = mapped_column(Integer, default=0)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False)
    demo_scenario: Mapped[str] = mapped_column(String(64), default="")
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    #: Analysis diagnostics that have no column of their own: OCR reliability,
    #: reliability-gate state, domain OCR repairs, pipeline warnings, panel
    #: coverage and cross-source comparison. Nullable for older rows.
    analysis_meta: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    product: Mapped["Product | None"] = relationship(back_populates="inspections")
    inspector: Mapped["User | None"] = relationship(back_populates="inspections")
    images: Mapped[list["InspectionImage"]] = relationship(
        back_populates="inspection", cascade="all, delete-orphan"
    )
    declarations: Mapped[list["Declaration"]] = relationship(
        back_populates="inspection", cascade="all, delete-orphan"
    )
    checks: Mapped[list["ComplianceCheck"]] = relationship(
        back_populates="inspection", cascade="all, delete-orphan"
    )
    violations: Mapped[list["Violation"]] = relationship(
        back_populates="inspection", cascade="all, delete-orphan"
    )
    reports: Mapped[list["Report"]] = relationship(
        back_populates="inspection", cascade="all, delete-orphan"
    )


# --------------------------------------------------------------------------- #
# 4. Inspection images
# --------------------------------------------------------------------------- #
class InspectionImage(Base, TimestampMixin):
    __tablename__ = "inspection_images"

    id: Mapped[int] = mapped_column(primary_key=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey("inspections.id"), index=True)
    image_key: Mapped[str] = mapped_column(String(64))
    category: Mapped[str] = mapped_column(String(32), default=ImageCategory.OTHER.value)
    filename: Mapped[str] = mapped_column(String(255), default="")
    mime_type: Mapped[str] = mapped_column(String(64), default="image/png")
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    sha256: Mapped[str] = mapped_column(String(64), default="", index=True)

    #: Original upload, never mutated - the forensic baseline.
    image_data: Mapped[bytes] = mapped_column(LargeBinary)
    #: Result of the preprocessing pipeline, kept alongside the original.
    processed_data: Mapped[bytes | None] = mapped_column(LargeBinary)

    # Image quality metrics (see perception/quality.py)
    blur_score: Mapped[float] = mapped_column(Float, default=0.0)
    contrast_score: Mapped[float] = mapped_column(Float, default=0.0)
    brightness_score: Mapped[float] = mapped_column(Float, default=0.0)
    skew_angle: Mapped[float] = mapped_column(Float, default=0.0)
    quality_score: Mapped[float] = mapped_column(Float, default=0.0)

    #: Optional physical calibration for font-size estimation (Rule 7).
    calibration_mm_per_px: Mapped[float | None] = mapped_column(Float)
    calibration_note: Mapped[str] = mapped_column(String(255), default="")

    inspection: Mapped["Inspection"] = relationship(back_populates="images")
    ocr_results: Mapped[list["OcrResult"]] = relationship(
        back_populates="image", cascade="all, delete-orphan"
    )


# --------------------------------------------------------------------------- #
# 5. OCR results
# --------------------------------------------------------------------------- #
class OcrResult(Base, TimestampMixin):
    """One recognised text box. The atomic unit of perception evidence."""

    __tablename__ = "ocr_results"

    id: Mapped[int] = mapped_column(primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("inspection_images.id"), index=True)
    line_index: Mapped[int] = mapped_column(Integer, default=0)
    text: Mapped[str] = mapped_column(Text, default="")
    confidence: Mapped[float] = mapped_column(Float, default=0.0)

    # Axis-aligned bounding box in ORIGINAL image pixel coordinates.
    x1: Mapped[int] = mapped_column(Integer, default=0)
    y1: Mapped[int] = mapped_column(Integer, default=0)
    x2: Mapped[int] = mapped_column(Integer, default=0)
    y2: Mapped[int] = mapped_column(Integer, default=0)
    #: Full 4-point polygon, preserved for rotated text.
    polygon: Mapped[list | None] = mapped_column(JSON)

    char_height_px: Mapped[float] = mapped_column(Float, default=0.0)
    engine: Mapped[str] = mapped_column(String(48), default="")

    image: Mapped["InspectionImage"] = relationship(back_populates="ocr_results")

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)


# --------------------------------------------------------------------------- #
# 6. Declarations
# --------------------------------------------------------------------------- #
class Declaration(Base, TimestampMixin):
    """A structured field value extracted from OCR text, with provenance."""

    __tablename__ = "declarations"

    id: Mapped[int] = mapped_column(primary_key=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey("inspections.id"), index=True)
    field: Mapped[str] = mapped_column(String(48), index=True)
    value: Mapped[str] = mapped_column(Text, default="")
    normalized_value: Mapped[str] = mapped_column(Text, default="")
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    source: Mapped[str] = mapped_column(String(32), default=ExtractionSource.REGEX.value)

    # Link back to the exact pixels this value came from.
    source_image_id: Mapped[int | None] = mapped_column(ForeignKey("inspection_images.id"))
    source_ocr_id: Mapped[int | None] = mapped_column(ForeignKey("ocr_results.id"))
    raw_text: Mapped[str] = mapped_column(Text, default="")
    is_present: Mapped[bool] = mapped_column(Boolean, default=True)
    edited_by_user: Mapped[bool] = mapped_column(Boolean, default=False)

    inspection: Mapped["Inspection"] = relationship(back_populates="declarations")

    @property
    def field_enum(self) -> DeclarationField | None:
        try:
            return DeclarationField(self.field)
        except ValueError:
            return None


# --------------------------------------------------------------------------- #
# 7. Rules (mirror of the versioned JSON repository)
# --------------------------------------------------------------------------- #
class Rule(Base, TimestampMixin):
    """Database mirror of ``compliance/rules/*.json``.

    The JSON file remains the source of truth; this table exists so inspections
    can be joined against the rule text that was current when they ran.
    """

    __tablename__ = "rules"

    id: Mapped[int] = mapped_column(primary_key=True)
    rule_id: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    legal_reference: Mapped[str] = mapped_column(String(255), default="")
    title: Mapped[str] = mapped_column(String(255), default="")
    requirement: Mapped[str] = mapped_column(Text, default="")
    applicability: Mapped[str] = mapped_column(Text, default="")
    validation: Mapped[str] = mapped_column(Text, default="")
    severity: Mapped[str] = mapped_column(String(16), default=Severity.MEDIUM.value)
    source: Mapped[str] = mapped_column(String(255), default="")
    version: Mapped[str] = mapped_column(String(48), default="")
    category: Mapped[str] = mapped_column(String(48), default="")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


# --------------------------------------------------------------------------- #
# 8. Compliance checks
# --------------------------------------------------------------------------- #
class ComplianceCheck(Base, TimestampMixin):
    """Outcome of evaluating one rule against one inspection."""

    __tablename__ = "compliance_checks"

    id: Mapped[int] = mapped_column(primary_key=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey("inspections.id"), index=True)
    rule_id: Mapped[str] = mapped_column(String(32), index=True)
    applicability: Mapped[str] = mapped_column(String(32), default=Applicability.MANDATORY.value)
    result: Mapped[str] = mapped_column(String(32), default=CheckResult.PASS.value)
    field: Mapped[str] = mapped_column(String(48), default="")
    expected: Mapped[str] = mapped_column(Text, default="")
    detected: Mapped[str] = mapped_column(Text, default="")
    reason: Mapped[str] = mapped_column(Text, default="")
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    details: Mapped[dict | None] = mapped_column(JSON)

    inspection: Mapped["Inspection"] = relationship(back_populates="checks")


# --------------------------------------------------------------------------- #
# 9. Violations
# --------------------------------------------------------------------------- #
class Violation(Base, TimestampMixin):
    __tablename__ = "violations"

    id: Mapped[int] = mapped_column(primary_key=True)
    violation_ref: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey("inspections.id"), index=True)
    check_id: Mapped[int | None] = mapped_column(ForeignKey("compliance_checks.id"))
    rule_id: Mapped[str] = mapped_column(String(32), index=True)

    severity: Mapped[str] = mapped_column(String(16), default=Severity.MEDIUM.value, index=True)
    field: Mapped[str] = mapped_column(String(48), default="")
    expected: Mapped[str] = mapped_column(Text, default="")
    detected: Mapped[str] = mapped_column(Text, default="")
    reason: Mapped[str] = mapped_column(Text, default="")
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(
        String(40), default=ViolationStatus.AI_FLAGGED.value, index=True
    )
    legal_reference: Mapped[str] = mapped_column(String(255), default="")
    recommended_action: Mapped[str] = mapped_column(Text, default="")

    inspection: Mapped["Inspection"] = relationship(back_populates="violations")
    evidence: Mapped[list["Evidence"]] = relationship(
        back_populates="violation", cascade="all, delete-orphan"
    )
    decisions: Mapped[list["ReviewDecision"]] = relationship(
        back_populates="violation", cascade="all, delete-orphan"
    )

    @property
    def severity_enum(self) -> Severity:
        try:
            return Severity(self.severity)
        except ValueError:
            return Severity.MEDIUM


# --------------------------------------------------------------------------- #
# 10. Evidence
# --------------------------------------------------------------------------- #
class Evidence(Base, TimestampMixin):
    """A cropped, annotated image region proving a finding."""

    __tablename__ = "evidence"

    id: Mapped[int] = mapped_column(primary_key=True)
    violation_id: Mapped[int] = mapped_column(ForeignKey("violations.id"), index=True)
    image_id: Mapped[int | None] = mapped_column(ForeignKey("inspection_images.id"))
    ocr_result_id: Mapped[int | None] = mapped_column(ForeignKey("ocr_results.id"))
    caption: Mapped[str] = mapped_column(String(255), default="")
    snippet: Mapped[str] = mapped_column(Text, default="")
    x1: Mapped[int] = mapped_column(Integer, default=0)
    y1: Mapped[int] = mapped_column(Integer, default=0)
    x2: Mapped[int] = mapped_column(Integer, default=0)
    y2: Mapped[int] = mapped_column(Integer, default=0)
    crop_data: Mapped[bytes | None] = mapped_column(LargeBinary)
    is_user_supplied: Mapped[bool] = mapped_column(Boolean, default=False)

    violation: Mapped["Violation"] = relationship(back_populates="evidence")


# --------------------------------------------------------------------------- #
# 11. Review decisions
# --------------------------------------------------------------------------- #
class ReviewDecision(Base, TimestampMixin):
    """Immutable log of inspector judgements - the human stays authoritative."""

    __tablename__ = "review_decisions"

    id: Mapped[int] = mapped_column(primary_key=True)
    violation_id: Mapped[int] = mapped_column(ForeignKey("violations.id"), index=True)
    reviewer_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    reviewer_name: Mapped[str] = mapped_column(String(128), default="")
    decision: Mapped[str] = mapped_column(String(40), default="")
    comment: Mapped[str] = mapped_column(Text, default="")

    violation: Mapped["Violation"] = relationship(back_populates="decisions")


# --------------------------------------------------------------------------- #
# 12. Reports
# --------------------------------------------------------------------------- #
class Report(Base, TimestampMixin):
    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(primary_key=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey("inspections.id"), index=True)
    report_ref: Mapped[str] = mapped_column(String(40), index=True)
    fmt: Mapped[str] = mapped_column(String(16), default="PDF")
    filename: Mapped[str] = mapped_column(String(255), default="")
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    generated_by: Mapped[str] = mapped_column(String(128), default="")
    file_data: Mapped[bytes | None] = mapped_column(LargeBinary)

    inspection: Mapped["Inspection"] = relationship(back_populates="reports")


# --------------------------------------------------------------------------- #
# 13. Audit log
# --------------------------------------------------------------------------- #
class AuditLog(Base, TimestampMixin):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    username: Mapped[str] = mapped_column(String(64), default="", index=True)
    action: Mapped[str] = mapped_column(String(64), index=True)
    entity_type: Mapped[str] = mapped_column(String(48), default="")
    entity_id: Mapped[str] = mapped_column(String(48), default="")
    detail: Mapped[str] = mapped_column(Text, default="")
