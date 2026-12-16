"""Editable DOCX compliance report generation (python-docx).

Mirrors the PDF content exactly - both renderers consume the same
:class:`~metriguard.reporting.data.ReportPayload` - but produces a document an
officer can edit before filing.
"""

from __future__ import annotations

import io
import logging
from datetime import datetime

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from ..core.config import APP_NAME, APP_TAGLINE
from ..core.enums import DeclarationField
from .data import ReportPayload, result_label, status_label

logger = logging.getLogger(__name__)

BRAND = RGBColor(0x0F, 0x3D, 0x3E)
MUTED = RGBColor(0x5B, 0x60, 0x68)

SEVERITY_HEX = {
    "CRITICAL": "B3261E",
    "HIGH": "D9480F",
    "MEDIUM": "B88400",
    "LOW": "2F6F4E",
    "INFO": "5B6068",
}
VERDICT_HEX = {
    "COMPLIANT": "2F6F4E",
    "NON_COMPLIANT": "B3261E",
    "REVIEW_REQUIRED": "B88400",
    "INCONCLUSIVE": "5B6068",
}


def _shade(cell, hex_colour: str) -> None:
    """Apply a solid background fill to a table cell."""
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_colour)
    cell._tc.get_or_add_tcPr().append(shd)


def _set_cell_text(cell, text: str, *, bold=False, size=9, colour: RGBColor | None = None):
    cell.text = ""
    para = cell.paragraphs[0]
    run = para.add_run(text or "—")
    run.bold = bold
    run.font.size = Pt(size)
    if colour is not None:
        run.font.color.rgb = colour
    return para


def _kv_table(doc, rows: list[tuple[str, str]]) -> None:
    table = doc.add_table(rows=0, cols=2)
    table.style = "Table Grid"
    for key, value in rows:
        cells = table.add_row().cells
        _set_cell_text(cells[0], key, bold=True)
        _shade(cells[0], "F6F7F9")
        _set_cell_text(cells[1], value)
    table.columns[0].width = Inches(2.1)
    table.columns[1].width = Inches(4.4)


def _heading(doc, text: str, level: int = 1) -> None:
    para = doc.add_heading(text, level=level)
    for run in para.runs:
        run.font.color.rgb = BRAND


def generate_docx(payload: ReportPayload) -> bytes:
    """Render the inspection report as DOCX bytes."""
    doc = Document()
    insp = payload.inspection

    section = doc.sections[0]
    section.left_margin = section.right_margin = Inches(0.7)

    # Running footer with the non-legal-determination notice.
    footer = section.footer.paragraphs[0]
    footer.text = (
        "Automated screening output - not a legal determination of non-compliance."
    )
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in footer.runs:
        run.font.size = Pt(7.5)
        run.font.color.rgb = MUTED

    # ---- Title ----------------------------------------------------------- #
    title = doc.add_paragraph()
    run = title.add_run("Legal Metrology Compliance Inspection Report")
    run.bold = True
    run.font.size = Pt(18)
    run.font.color.rgb = BRAND

    sub = doc.add_paragraph()
    run = sub.add_run(
        f"{APP_NAME} · {APP_TAGLINE} · Ruleset {insp.ruleset_version or 'LMPC-2011'}\n"
        f"Generated {payload.generated_at:%d %B %Y, %H:%M} by {payload.generated_by}"
    )
    run.font.size = Pt(9)
    run.font.color.rgb = MUTED

    if insp.is_demo:
        banner = doc.add_table(rows=1, cols=1)
        cell = banner.rows[0].cells[0]
        _shade(cell, "8A5A00")
        para = _set_cell_text(
            cell, "SYNTHETIC DEMONSTRATION DATA — NOT A REAL INSPECTION",
            bold=True, size=9, colour=RGBColor(0xFF, 0xFF, 0xFF),
        )
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # ---- Verdict --------------------------------------------------------- #
    verdict_tbl = doc.add_table(rows=1, cols=1)
    cell = verdict_tbl.rows[0].cells[0]
    _shade(cell, VERDICT_HEX.get(insp.verdict, "5B6068"))
    para = _set_cell_text(
        cell, payload.verdict.label.upper(), bold=True, size=15,
        colour=RGBColor(0xFF, 0xFF, 0xFF),
    )
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER

    counts = payload.counts
    summary = doc.add_paragraph()
    run = summary.add_run(
        f"Compliance indicator {insp.compliance_score:.0f}/100  ·  "
        f"{counts['passed']} passed  ·  {counts['failed']} failed  ·  "
        f"{counts['review']} require review  ·  "
        f"{len(payload.violations)} finding(s) raised"
    )
    run.bold = True
    run.font.size = Pt(10)
    summary.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # ---- 1. Particulars --------------------------------------------------- #
    _heading(doc, "1. Inspection particulars", 1)
    _kv_table(doc, [
        ("Inspection reference", payload.reference),
        ("Date and time", f"{insp.created_at:%d %B %Y, %H:%M}"),
        ("Inspecting officer", payload.inspector_name),
        ("Location", insp.location or "—"),
        ("Product", payload.product_name),
        ("Product category",
         f"{insp.product_category.replace('_', ' ').title()} "
         f"(confidence {insp.category_confidence:.0%})"),
        ("Imported commodity", "Yes" if insp.is_imported else "No"),
        ("Ruleset version", insp.ruleset_version or "—"),
        ("OCR engine", insp.ocr_engine or "—"),
        ("LLM extraction assist", "Enabled" if insp.llm_assisted else "Disabled"),
        ("Processing time", f"{insp.processing_ms} ms"),
    ])

    # ---- 2. Score breakdown ------------------------------------------------ #
    _heading(doc, "2. Compliance indicator breakdown", 1)
    table = doc.add_table(rows=1, cols=3)
    table.style = "Table Grid"
    for i, head in enumerate(("Component", "Score", "Weight")):
        _set_cell_text(table.rows[0].cells[i], head, bold=True,
                       colour=RGBColor(0xFF, 0xFF, 0xFF))
        _shade(table.rows[0].cells[i], "0F3D3E")
    for name, value, weight in (
        ("Declaration completeness", insp.completeness_score, "40%"),
        ("Content validation", insp.content_score, "25%"),
        ("Readability indicator", insp.readability_score, "20%"),
        ("Cross-source consistency", insp.consistency_score, "15%"),
    ):
        cells = table.add_row().cells
        _set_cell_text(cells[0], name)
        _set_cell_text(cells[1], f"{value:.1f} / 100")
        _set_cell_text(cells[2], weight)

    note = doc.add_paragraph()
    run = note.add_run(
        "The compliance indicator is a transparent triage aid. It is not a legal conclusion."
    )
    run.italic = True
    run.font.size = Pt(8)
    run.font.color.rgb = MUTED

    # ---- 3. Declarations --------------------------------------------------- #
    _heading(doc, "3. Extracted declarations", 1)
    if payload.declarations:
        table = doc.add_table(rows=1, cols=4)
        table.style = "Table Grid"
        for i, head in enumerate(("Declaration", "Detected value", "Confidence", "Source")):
            _set_cell_text(table.rows[0].cells[i], head, bold=True,
                           colour=RGBColor(0xFF, 0xFF, 0xFF))
            _shade(table.rows[0].cells[i], "0F3D3E")
        for d in payload.declarations:
            try:
                label = DeclarationField(d.field).label
            except ValueError:
                label = d.field
            cells = table.add_row().cells
            _set_cell_text(cells[0], label)
            _set_cell_text(cells[1], d.value or "—")
            _set_cell_text(cells[2], f"{d.confidence:.0%}")
            _set_cell_text(cells[3], d.source.replace("_", " ").title())
    else:
        doc.add_paragraph("No declarations could be extracted.")

    # ---- 4. Rule assessment ------------------------------------------------ #
    _heading(doc, "4. Rule-by-rule compliance assessment", 1)
    from ..compliance.engine import get_rule

    table = doc.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    for i, head in enumerate(("Rule", "Legal reference", "Applicability", "Result")):
        _set_cell_text(table.rows[0].cells[i], head, bold=True,
                       colour=RGBColor(0xFF, 0xFF, 0xFF))
        _shade(table.rows[0].cells[i], "0F3D3E")
    for c in payload.checks:
        rule = get_rule(c.rule_id) or {}
        cells = table.add_row().cells
        _set_cell_text(cells[0], f"{c.rule_id} — {rule.get('title', '')}", size=8)
        _set_cell_text(cells[1], rule.get("legal_reference", ""), size=8)
        _set_cell_text(cells[2], c.applicability.replace("_", " ").title(), size=8)
        _set_cell_text(cells[3], result_label(c.result), size=8)

    # ---- 5. Findings -------------------------------------------------------- #
    doc.add_section(WD_SECTION.NEW_PAGE)
    _heading(doc, "5. Findings, evidence and review decisions", 1)

    if not payload.violations:
        doc.add_paragraph("No findings were raised. All applicable checks passed.")
    else:
        for index, v in enumerate(payload.violations, start=1):
            head_tbl = doc.add_table(rows=1, cols=2)
            _shade(head_tbl.rows[0].cells[0], "0F3D3E")
            _set_cell_text(head_tbl.rows[0].cells[0], f"{index}. {v.title}",
                           bold=True, size=10, colour=RGBColor(0xFF, 0xFF, 0xFF))
            _shade(head_tbl.rows[0].cells[1], SEVERITY_HEX.get(v.severity, "5B6068"))
            badge_text = f"{result_label(v.check_result).upper()} · {v.severity}" if v.check_result else v.severity
            para = _set_cell_text(head_tbl.rows[0].cells[1], badge_text, bold=True,
                                  size=9, colour=RGBColor(0xFF, 0xFF, 0xFF))
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            head_tbl.columns[0].width = Inches(5.0)
            head_tbl.columns[1].width = Inches(1.5)

            _kv_table(doc, [
                ("Finding reference", v.ref),
                ("Rule", f"{v.rule_id} — {v.title}"),
                ("Assessment", result_label(v.check_result)),
                ("Legal reference", v.legal_reference),
                ("Declaration", v.field_label),
                ("Requirement", v.expected),
                ("Detected", v.detected),
                ("Basis of finding", v.reason),
                ("Automated confidence", f"{v.confidence:.0%}"),
                ("Status", status_label(v.status)),
                ("Recommended action", v.recommended_action),
            ])

            for ev in v.evidence[:2]:
                if not ev.crop_data:
                    continue
                try:
                    doc.add_picture(io.BytesIO(ev.crop_data), width=Inches(3.6))
                except Exception:
                    logger.exception("Failed to embed evidence image in DOCX")
                    continue
                cap = doc.add_paragraph()
                run = cap.add_run(f"Evidence: {ev.caption}")
                run.italic = True
                run.font.size = Pt(8)
                run.font.color.rgb = MUTED

            for d in v.decisions:
                para = doc.add_paragraph()
                run = para.add_run(
                    f"{d.created_at:%d %b %Y %H:%M} — {d.decision} by "
                    f"{d.reviewer_name or 'Unknown'}"
                    + (f": {d.comment}" if d.comment else "")
                )
                run.font.size = Pt(8)

            doc.add_paragraph()

    # ---- 6. Photographs ------------------------------------------------------ #
    doc.add_section(WD_SECTION.NEW_PAGE)
    _heading(doc, "6. Package photographs", 1)
    for img in payload.images:
        if not img.image_data:
            continue
        try:
            doc.add_picture(io.BytesIO(img.image_data), width=Inches(4.4))
        except Exception:
            logger.exception("Failed to embed photograph in DOCX")
            continue
        cap = doc.add_paragraph()
        run = cap.add_run(
            f"{img.category.replace('_', ' ').title()} — {img.filename} "
            f"({img.width}×{img.height} px, quality {img.quality_score:.0f}/100)"
        )
        run.italic = True
        run.font.size = Pt(8)
        run.font.color.rgb = MUTED

    # ---- 7. Declaration + disclaimer ------------------------------------------ #
    _heading(doc, "7. Officer's declaration", 1)
    doc.add_paragraph(insp.remarks or "No remarks recorded.")
    doc.add_paragraph()
    doc.add_paragraph("_________________________          _________________________")
    para = doc.add_paragraph()
    run = para.add_run("Signature of Inspecting Officer                     Date")
    run.font.size = Pt(8)
    run.font.color.rgb = MUTED

    doc.add_paragraph()
    para = doc.add_paragraph()
    run = para.add_run("Legal disclaimer")
    run.bold = True
    run.font.size = Pt(8.5)
    para = doc.add_paragraph()
    run = para.add_run(payload.disclaimer)
    run.italic = True
    run.font.size = Pt(7.5)
    run.font.color.rgb = MUTED

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def generate_docx_for_inspection(
    inspection_id: int, generated_by: str = ""
) -> tuple[bytes, str]:
    """Convenience wrapper returning (docx_bytes, suggested_filename)."""
    from .data import build_report_payload

    payload = build_report_payload(inspection_id, generated_by=generated_by)
    data = generate_docx(payload)
    stamp = datetime.now().strftime("%Y%m%d")
    return data, f"MetriGuard_Report_{payload.reference}_{stamp}.docx"
