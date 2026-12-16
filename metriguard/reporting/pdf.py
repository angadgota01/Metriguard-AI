"""PDF compliance report generation (ReportLab Platypus)."""

from __future__ import annotations

import io
import logging
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    BaseDocTemplate, Frame, HRFlowable, Image as RLImage, KeepTogether,
    PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle,
)

from ..core.config import APP_NAME, APP_TAGLINE
from ..core.enums import DeclarationField, Severity
from .data import ReportPayload, result_label, status_label

logger = logging.getLogger(__name__)

BRAND = colors.HexColor("#0F3D3E")
ACCENT = colors.HexColor("#C9A227")
INK = colors.HexColor("#1B1B1F")
MUTED = colors.HexColor("#5B6068")
RULE = colors.HexColor("#D8DCE2")

SEVERITY_COLORS = {
    Severity.CRITICAL.value: colors.HexColor("#B3261E"),
    Severity.HIGH.value: colors.HexColor("#D9480F"),
    Severity.MEDIUM.value: colors.HexColor("#B88400"),
    Severity.LOW.value: colors.HexColor("#2F6F4E"),
    Severity.INFO.value: colors.HexColor("#5B6068"),
}

VERDICT_COLORS = {
    "COMPLIANT": colors.HexColor("#2F6F4E"),
    "NON_COMPLIANT": colors.HexColor("#B3261E"),
    "REVIEW_REQUIRED": colors.HexColor("#B88400"),
    "INCONCLUSIVE": colors.HexColor("#5B6068"),
}


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "title", parent=base["Title"], fontName="Helvetica-Bold",
            fontSize=19, leading=23, textColor=BRAND, alignment=TA_LEFT, spaceAfter=2,
        ),
        "subtitle": ParagraphStyle(
            "subtitle", parent=base["Normal"], fontName="Helvetica",
            fontSize=9.5, leading=13, textColor=MUTED, spaceAfter=10,
        ),
        "h2": ParagraphStyle(
            "h2", parent=base["Heading2"], fontName="Helvetica-Bold",
            fontSize=12.5, leading=16, textColor=BRAND, spaceBefore=13, spaceAfter=6,
        ),
        "h3": ParagraphStyle(
            "h3", parent=base["Heading3"], fontName="Helvetica-Bold",
            fontSize=10.5, leading=14, textColor=INK, spaceBefore=8, spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "body", parent=base["Normal"], fontName="Helvetica",
            fontSize=9, leading=12.6, textColor=INK,
        ),
        "small": ParagraphStyle(
            "small", parent=base["Normal"], fontName="Helvetica",
            fontSize=7.8, leading=10.6, textColor=MUTED,
        ),
        "cell": ParagraphStyle(
            "cell", parent=base["Normal"], fontName="Helvetica",
            fontSize=8.2, leading=11, textColor=INK,
        ),
        "cellb": ParagraphStyle(
            "cellb", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=8.2, leading=11, textColor=INK,
        ),
        "disclaimer": ParagraphStyle(
            "disclaimer", parent=base["Normal"], fontName="Helvetica-Oblique",
            fontSize=7.6, leading=10.4, textColor=MUTED,
        ),
        "verdict": ParagraphStyle(
            "verdict", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=15, leading=18, alignment=TA_CENTER, textColor=colors.white,
        ),
        "metric": ParagraphStyle(
            "metric", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=15, leading=18, alignment=TA_CENTER, textColor=BRAND,
        ),
        "metriclabel": ParagraphStyle(
            "metriclabel", parent=base["Normal"], fontName="Helvetica",
            fontSize=7.4, leading=9.4, alignment=TA_CENTER, textColor=MUTED,
        ),
    }


def _header_footer(payload: ReportPayload):
    """Return a canvas callback drawing the running header and footer."""

    def draw(canvas, doc):
        canvas.saveState()
        width, height = A4

        canvas.setFillColor(BRAND)
        canvas.rect(0, height - 16 * mm, width, 16 * mm, stroke=0, fill=1)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 10.5)
        canvas.drawString(16 * mm, height - 10.5 * mm, APP_NAME.upper())
        canvas.setFont("Helvetica", 7.6)
        canvas.drawRightString(
            width - 16 * mm, height - 10.5 * mm,
            f"Inspection {payload.reference}",
        )

        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.5)
        canvas.line(16 * mm, 13 * mm, width - 16 * mm, 13 * mm)
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 7)
        canvas.drawString(
            16 * mm, 9 * mm,
            "Automated screening output - not a legal determination of non-compliance.",
        )
        canvas.drawRightString(width - 16 * mm, 9 * mm, f"Page {doc.page}")
        canvas.restoreState()

    return draw


def _kv_table(rows: list[tuple[str, str]], st: dict, col_widths=(46 * mm, 118 * mm)) -> Table:
    data = [
        [Paragraph(k, st["cellb"]), Paragraph(v or "—", st["cell"])] for k, v in rows
    ]
    table = Table(data, colWidths=list(col_widths), hAlign="LEFT")
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -2), 0.4, RULE),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F6F7F9")),
    ]))
    return table


def _image_flowable(data: bytes, max_w: float, max_h: float) -> RLImage | None:
    """Scale image bytes to fit a box while preserving aspect ratio."""
    if not data:
        return None
    try:
        reader = ImageReader(io.BytesIO(data))
        iw, ih = reader.getSize()
        if iw <= 0 or ih <= 0:
            return None
        scale = min(max_w / iw, max_h / ih)
        return RLImage(io.BytesIO(data), width=iw * scale, height=ih * scale)
    except Exception:
        logger.exception("Failed to embed image in PDF")
        return None


def generate_pdf(payload: ReportPayload) -> bytes:
    """Render the inspection report as PDF bytes."""
    st = _styles()
    buffer = io.BytesIO()

    doc = BaseDocTemplate(
        buffer, pagesize=A4,
        leftMargin=16 * mm, rightMargin=16 * mm,
        topMargin=22 * mm, bottomMargin=17 * mm,
        title=f"Compliance Report {payload.reference}",
        author=APP_NAME, subject="Legal Metrology compliance screening report",
    )
    frame = Frame(
        doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main"
    )
    doc.addPageTemplates([
        PageTemplate(id="std", frames=[frame], onPage=_header_footer(payload))
    ])

    story: list = []
    insp = payload.inspection

    # ---- Title ---------------------------------------------------------- #
    story.append(Paragraph("Legal Metrology Compliance Inspection Report", st["title"]))
    story.append(Paragraph(
        f"{APP_TAGLINE} · Ruleset {insp.ruleset_version or 'LMPC-2011'} · "
        f"Generated {payload.generated_at:%d %B %Y, %H:%M}", st["subtitle"],
    ))
    if insp.is_demo:
        story.append(_banner(
            "SYNTHETIC DEMONSTRATION DATA — NOT A REAL INSPECTION",
            colors.HexColor("#8A5A00"), st,
        ))
        story.append(Spacer(1, 5))

    # ---- Verdict + scores ------------------------------------------------ #
    verdict_colour = VERDICT_COLORS.get(insp.verdict, MUTED)
    verdict_tbl = Table(
        [[Paragraph(payload.verdict.label.upper(), st["verdict"])]],
        colWidths=[doc.width], rowHeights=[15 * mm],
    )
    verdict_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), verdict_colour),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(verdict_tbl)
    story.append(Spacer(1, 7))

    counts = payload.counts
    metrics = [
        (f"{insp.compliance_score:.0f}", "Compliance indicator"),
        (str(counts["passed"]), "Checks passed"),
        (str(counts["failed"]), "Checks failed"),
        (str(counts["review"]), "Require review"),
        (str(len(payload.violations)), "Findings raised"),
    ]
    metric_tbl = Table(
        [
            [Paragraph(v, st["metric"]) for v, _ in metrics],
            [Paragraph(k, st["metriclabel"]) for _, k in metrics],
        ],
        colWidths=[doc.width / len(metrics)] * len(metrics),
    )
    metric_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F6F7F9")),
        ("BOX", (0, 0), (-1, -1), 0.5, RULE),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, RULE),
        ("TOPPADDING", (0, 0), (-1, 0), 7),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 7),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(metric_tbl)

    # ---- Inspection particulars ------------------------------------------ #
    story.append(Paragraph("1. Inspection particulars", st["h2"]))
    story.append(_kv_table([
        ("Inspection reference", payload.reference),
        ("Date and time", f"{insp.created_at:%d %B %Y, %H:%M}"),
        ("Inspecting officer", payload.inspector_name),
        ("Location", insp.location or "—"),
        ("Product", payload.product_name),
        ("Product category", f"{insp.product_category.replace('_', ' ').title()} "
                             f"(confidence {insp.category_confidence:.0%})"),
        ("Imported commodity", "Yes" if insp.is_imported else "No"),
        ("Ruleset version", insp.ruleset_version or "—"),
        ("OCR engine", insp.ocr_engine or "—"),
        ("LLM extraction assist", "Enabled" if insp.llm_assisted else "Disabled"),
        ("Processing time", f"{insp.processing_ms} ms"),
    ], st, col_widths=(46 * mm, doc.width - 46 * mm)))

    # ---- Score breakdown -------------------------------------------------- #
    story.append(Paragraph("2. Compliance indicator breakdown", st["h2"]))
    score_rows = [["Component", "Score", "Weight"]] + [
        [Paragraph(n, st["cell"]), Paragraph(f"{v:.1f} / 100", st["cell"]),
         Paragraph(w, st["cell"])]
        for n, v, w in (
            ("Declaration completeness", insp.completeness_score, "40%"),
            ("Content validation", insp.content_score, "25%"),
            ("Readability indicator", insp.readability_score, "20%"),
            ("Cross-source consistency", insp.consistency_score, "15%"),
        )
    ]
    score_tbl = Table(score_rows, colWidths=[doc.width * 0.5, doc.width * 0.28, doc.width * 0.22])
    score_tbl.setStyle(_grid_style())
    story.append(score_tbl)
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "The compliance indicator is a transparent triage aid computed from the "
        "components above. It is not a legal conclusion.", st["small"],
    ))

    # ---- Declarations ----------------------------------------------------- #
    story.append(Paragraph("3. Extracted declarations", st["h2"]))
    if payload.declarations:
        rows = [["Declaration", "Detected value", "Confidence", "Source"]]
        for d in payload.declarations:
            try:
                label = DeclarationField(d.field).label
            except ValueError:
                label = d.field
            rows.append([
                Paragraph(label, st["cell"]),
                Paragraph(d.value or "—", st["cell"]),
                Paragraph(f"{d.confidence:.0%}", st["cell"]),
                Paragraph(d.source.replace("_", " ").title(), st["cell"]),
            ])
        tbl = Table(rows, colWidths=[doc.width * 0.27, doc.width * 0.43,
                                     doc.width * 0.14, doc.width * 0.16])
        tbl.setStyle(_grid_style())
        story.append(tbl)
    else:
        story.append(Paragraph("No declarations could be extracted.", st["body"]))

    # ---- Compliance checks ------------------------------------------------ #
    story.append(PageBreak())
    story.append(Paragraph("4. Rule-by-rule compliance assessment", st["h2"]))
    rows = [["Rule", "Legal reference", "Applicability", "Result"]]
    for c in payload.checks:
        from ..compliance.engine import get_rule

        rule = get_rule(c.rule_id) or {}
        rows.append([
            Paragraph(f"<b>{c.rule_id}</b><br/>{rule.get('title', '')}", st["cell"]),
            Paragraph(rule.get("legal_reference", ""), st["cell"]),
            Paragraph(c.applicability.replace("_", " ").title(), st["cell"]),
            Paragraph(result_label(c.result), st["cell"]),
        ])
    checks_tbl = Table(
        rows, colWidths=[doc.width * 0.34, doc.width * 0.30, doc.width * 0.18, doc.width * 0.18],
        repeatRows=1,
    )
    checks_tbl.setStyle(_grid_style())
    story.append(checks_tbl)

    # ---- Findings and evidence -------------------------------------------- #
    story.append(PageBreak())
    story.append(Paragraph("5. Findings, evidence and review decisions", st["h2"]))

    if not payload.violations:
        story.append(Paragraph(
            "No findings were raised. All applicable checks passed.", st["body"]
        ))
    else:
        for i, v in enumerate(payload.violations, start=1):
            story.append(_violation_block(v, i, st, doc.width))
            story.append(Spacer(1, 9))

    # ---- Photographs ------------------------------------------------------- #
    story.append(PageBreak())
    story.append(Paragraph("6. Package photographs", st["h2"]))
    for img in payload.images:
        flow = _image_flowable(img.image_data, doc.width * 0.62, 82 * mm)
        if flow is None:
            continue
        caption = (
            f"<b>{img.category.replace('_', ' ').title()}</b> — {img.filename} "
            f"({img.width}×{img.height} px, quality {img.quality_score:.0f}/100)"
        )
        story.append(KeepTogether([
            flow, Spacer(1, 3), Paragraph(caption, st["small"]), Spacer(1, 9),
        ]))

    # ---- Declaration and disclaimer ---------------------------------------- #
    story.append(Paragraph("7. Officer's declaration", st["h2"]))
    story.append(Paragraph(insp.remarks or "No remarks recorded.", st["body"]))
    story.append(Spacer(1, 16))

    sign = Table(
        [[Paragraph("", st["cell"]), Paragraph("", st["cell"])],
         [Paragraph("Signature of Inspecting Officer", st["small"]),
          Paragraph("Date", st["small"])]],
        colWidths=[doc.width * 0.55, doc.width * 0.45], rowHeights=[14 * mm, 6 * mm],
    )
    sign.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (0, 0), 0.6, INK),
        ("LINEBELOW", (1, 0), (1, 0), 0.6, INK),
        ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
    ]))
    story.append(sign)

    story.append(Spacer(1, 12))
    story.append(HRFlowable(width="100%", color=RULE, thickness=0.6))
    story.append(Spacer(1, 5))
    story.append(Paragraph("<b>Legal disclaimer</b>", st["small"]))
    story.append(Paragraph(payload.disclaimer, st["disclaimer"]))

    doc.build(story)
    return buffer.getvalue()


def _banner(text: str, colour, st: dict) -> Table:
    tbl = Table([[Paragraph(f"<b>{text}</b>", ParagraphStyle(
        "b", fontName="Helvetica-Bold", fontSize=8.5, leading=11,
        textColor=colors.white, alignment=TA_CENTER,
    ))]], colWidths=[None])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colour),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return tbl


def _grid_style() -> TableStyle:
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BRAND),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.2),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FAFBFC")]),
    ])


def _violation_block(v, index: int, st: dict, width: float) -> KeepTogether:
    """One finding: header chip, evidence chain table, crop and decisions."""
    sev_colour = SEVERITY_COLORS.get(v.severity, MUTED)

    header = Table(
        [[Paragraph(
            f"<b>{index}. {v.title}</b>", ParagraphStyle(
                "vh", fontName="Helvetica-Bold", fontSize=9.5, leading=12.5,
                textColor=colors.white,
            )),
          Paragraph(
            f"<b>{result_label(v.check_result).upper()} · {v.severity}</b>" if v.check_result else f"<b>{v.severity}</b>",
            ParagraphStyle(
                "vs", fontName="Helvetica-Bold", fontSize=8, leading=11,
                textColor=colors.white, alignment=TA_CENTER,
            ))]],
        colWidths=[width * 0.72, width * 0.28],
    )
    header.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), BRAND),
        ("BACKGROUND", (1, 0), (1, 0), sev_colour),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (0, 0), 7),
    ]))

    rows = [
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
    ]
    body = _kv_table(rows, st, col_widths=(38 * mm, width - 38 * mm))

    parts = [header, Spacer(1, 3), body]

    for ev in v.evidence[:2]:
        flow = _image_flowable(ev.crop_data, width * 0.5, 52 * mm)
        if flow is None:
            continue
        parts.extend([
            Spacer(1, 5),
            Paragraph("Evidence", st["h3"]),
            flow,
            Spacer(1, 2),
            Paragraph(ev.caption, st["small"]),
        ])
        if ev.snippet:
            parts.append(Paragraph(f"OCR text: <i>{ev.snippet[:220]}</i>", st["small"]))

    if v.decisions:
        parts.extend([Spacer(1, 5), Paragraph("Review history", st["h3"])])
        for d in v.decisions:
            parts.append(Paragraph(
                f"{d.created_at:%d %b %Y %H:%M} — <b>{d.decision}</b> by "
                f"{d.reviewer_name or 'Unknown'}"
                + (f": {d.comment}" if d.comment else ""),
                st["small"],
            ))

    return KeepTogether(parts)


def generate_pdf_for_inspection(inspection_id: int, generated_by: str = "") -> tuple[bytes, str]:
    """Convenience wrapper returning (pdf_bytes, suggested_filename)."""
    from .data import build_report_payload

    payload = build_report_payload(inspection_id, generated_by=generated_by)
    data = generate_pdf(payload)
    stamp = datetime.now().strftime("%Y%m%d")
    return data, f"MetriGuard_Report_{payload.reference}_{stamp}.pdf"
