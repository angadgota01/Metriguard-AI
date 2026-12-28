"""Generate the MetriGuard AI Experiential Learning Final Report in the exact
RVCE format of CascadeGuard_EL_Report_Final.pdf.

Usage:
    python3.14 scripts/build_el_report.py
"""

from __future__ import annotations

import io
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (
    BaseDocTemplate, Frame, HRFlowable, Image, NextPageTemplate, PageBreak,
    PageTemplate, Paragraph, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "MetriGuard_AI_EL_Report_Final.pdf"
LOGO_PATH = Path("/tmp/report_assets/rvce_logo.png")

NAVY = colors.HexColor("#0F2C59")
DARK = colors.HexColor("#111827")
MUTED = colors.HexColor("#4B5563")
RULE_GRAY = colors.HexColor("#9CA3AF")
ROW_ALT = colors.HexColor("#F8FAFC")
BLUE_ACCENT = colors.HexColor("#1D4ED8")
TEAL_ACCENT = colors.HexColor("#0F766E")
AMBER_ACCENT = colors.HexColor("#B45309")
RED_ACCENT = colors.HexColor("#B91C1C")
LIGHT_BLUE = colors.HexColor("#EFF6FF")
LIGHT_TEAL = colors.HexColor("#F0FDFA")
LIGHT_AMBER = colors.HexColor("#FFFBEB")
LIGHT_RED = colors.HexColor("#FEF2F2")


class NumberedCanvas(rl_canvas.Canvas):
    """Two-pass canvas that prints 'Page X | N' on all content pages (skipping cover)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total_content_pages = max(1, len(self._saved_page_states) - 1)
        for idx, state in enumerate(self._saved_page_states):
            self.__dict__.update(state)
            if idx >= 1:
                self._draw_page_number(idx, total_content_pages)
            super().showPage()
        super().save()

    def _draw_page_number(self, page_no: int, total_pages: int):
        w, _ = A4
        self.saveState()
        self.setFont("Helvetica", 9)
        self.setFillColor(colors.HexColor("#1E40AF"))
        self.drawRightString(w - 18 * mm, 12 * mm, f"Page {page_no} | {total_pages}")
        self.restoreState()


def _content_header(canvas_obj, doc):
    """Draw the RVCE top-left header on content pages."""
    w, h = A4
    canvas_obj.saveState()
    if LOGO_PATH.exists():
        canvas_obj.drawImage(
            str(LOGO_PATH), 18 * mm, h - 22 * mm, width=14 * mm, height=14 * mm,
            preserveAspectRatio=True, mask="auto",
        )
    canvas_obj.setFillColor(DARK)
    canvas_obj.setFont("Helvetica-Bold", 10)
    canvas_obj.drawString(34 * mm, h - 13 * mm, "RV College of Engineering®")
    canvas_obj.setFont("Helvetica", 7.2)
    canvas_obj.setFillColor(MUTED)
    canvas_obj.drawString(
        34 * mm, h - 17 * mm,
        "Mysore Road, RV Vidyaniketan Post, Bengaluru - 560059, Karnataka, India",
    )
    canvas_obj.restoreState()


def _styles():
    base = getSampleStyleSheet()
    return {
        "cover_top": ParagraphStyle(
            "cover_top", parent=base["Normal"], fontName="Courier-Bold",
            fontSize=14, leading=20, alignment=TA_CENTER, textColor=DARK,
        ),
        "cover_year": ParagraphStyle(
            "cover_year", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=10, leading=14, alignment=TA_CENTER, textColor=DARK,
        ),
        "cover_label": ParagraphStyle(
            "cover_label", parent=base["Normal"], fontName="Courier-Bold",
            fontSize=12.5, leading=18, alignment=TA_CENTER, textColor=DARK,
        ),
        "cover_title": ParagraphStyle(
            "cover_title", parent=base["Normal"], fontName="Courier-Bold",
            fontSize=13.5, leading=18, alignment=TA_CENTER, textColor=DARK,
        ),
        "cover_meta": ParagraphStyle(
            "cover_meta", parent=base["Normal"], fontName="Times-Roman",
            fontSize=11.5, leading=16, alignment=TA_LEFT, textColor=DARK,
        ),
        "h1": ParagraphStyle(
            "h1", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=18, leading=22, spaceBefore=6, spaceAfter=8, textColor=DARK,
        ),
        "h2": ParagraphStyle(
            "h2", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=13, leading=17, spaceBefore=8, spaceAfter=5, textColor=DARK,
        ),
        "h3": ParagraphStyle(
            "h3", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=11, leading=14, spaceBefore=6, spaceAfter=3, textColor=DARK,
        ),
        "body": ParagraphStyle(
            "body", parent=base["Normal"], fontName="Helvetica",
            fontSize=10, leading=14.5, spaceAfter=6, alignment=TA_JUSTIFY, textColor=DARK,
        ),
        "bullet": ParagraphStyle(
            "bullet", parent=base["Normal"], fontName="Helvetica",
            fontSize=10, leading=14, leftIndent=14, firstLineIndent=-8,
            spaceAfter=3, alignment=TA_LEFT, textColor=DARK,
        ),
        "subbullet": ParagraphStyle(
            "subbullet", parent=base["Normal"], fontName="Helvetica",
            fontSize=9.8, leading=13.5, leftIndent=28, firstLineIndent=-8,
            spaceAfter=2.5, alignment=TA_LEFT, textColor=DARK,
        ),
        "caption": ParagraphStyle(
            "caption", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=9, leading=12, alignment=TA_CENTER, spaceBefore=3, spaceAfter=8, textColor=DARK,
        ),
        "cell": ParagraphStyle(
            "cell", parent=base["Normal"], fontName="Helvetica",
            fontSize=8.8, leading=11.5, textColor=DARK,
        ),
        "cellb": ParagraphStyle(
            "cellb", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=8.8, leading=11.5, textColor=DARK,
        ),
        "cellc": ParagraphStyle(
            "cellc", parent=base["Normal"], fontName="Helvetica",
            fontSize=8.8, leading=11.5, alignment=TA_CENTER, textColor=DARK,
        ),
    }


def _b(text: str, st) -> Paragraph:
    return Paragraph(f"•  {text}", st["bullet"])


def _sb(text: str, st) -> Paragraph:
    return Paragraph(f"◦  {text}", st["subbullet"])


def _hr() -> HRFlowable:
    return HRFlowable(width="100%", thickness=0.7, color=RULE_GRAY, spaceBefore=6, spaceAfter=8)


def _table(headers: list[str], rows: list[list[str]], col_widths: list[float], st, center_cols=()) -> Table:
    data = [[Paragraph(f"<b>{h}</b>", st["cellb"]) for h in headers]]
    for row in rows:
        data.append([
            Paragraph(val, st["cellc"] if idx in center_cols else st["cell"])
            for idx, val in enumerate(row)
        ])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E5E7EB")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#6B7280")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW_ALT]),
    ]))
    return t


def _draw_methodology_diagram(width_pt: float) -> Drawing:
    """Vector diagram for MetriGuard AI Methodology Flow."""
    h = 185
    d = Drawing(width_pt, h)
    # Outer container
    d.add(Rect(0, 0, width_pt, h, strokeColor=colors.HexColor("#CBD5E1"), fillColor=colors.white, strokeWidth=1))
    d.add(String(width_pt / 2, h - 16, "MetriGuard AI — Methodology Flow", fontName="Helvetica-Bold", fontSize=11, textAnchor="middle", fillColor=NAVY))

    tiers = [
        ("PERCEPTION", BLUE_ACCENT, LIGHT_BLUE, h - 68, [
            ("1. Upload & Validate", "Magic-byte, 10 MB"),
            ("2. Preprocess", "Deskew, CLAHE, M"),
            ("3. Multi-Engine OCR", "Gemini/Groq, MLP, Rapid"),
            ("4. Repair & Gate", "Lexicon + 45% check"),
        ]),
        ("INTERPRETATION", TEAL_ACCENT, LIGHT_TEAL, h - 120, [
            ("5. Regex & Spatial", "Row/col date pairing"),
            ("6. Grounded ML", "TF-IDF + LogReg"),
            ("7. Product Classifier", "8 classes + import"),
            ("8. E-Commerce Diff", "Listing vs package"),
        ]),
        ("COMPLIANCE & REVIEW", RED_ACCENT, LIGHT_RED, h - 172, [
            ("9. 22 Rule Validators", "LMPC 2011 JSON"),
            ("10. Score & Gate", "S <= 50 & severity"),
            ("11. Evidence Crops", "Invert M on original"),
            ("12. Review & Export", "PDF / DOCX + audit"),
        ]),
    ]
    label_w = 88
    usable_w = width_pt - label_w - 22
    box_w = (usable_w - 30) / 4.0
    for t_name, t_col, t_bg, y, boxes in tiers:
        d.add(Rect(8, y, label_w - 6, 40, rx=4, ry=4, fillColor=t_col, strokeColor=t_col))
        d.add(String(8 + (label_w - 6) / 2, y + 17, t_name, fontName="Helvetica-Bold", fontSize=6.8, textAnchor="middle", fillColor=colors.white))
        for i, (b_title, b_sub) in enumerate(boxes):
            x = label_w + 10 + i * (box_w + 10)
            d.add(Rect(x, y, box_w, 40, rx=4, ry=4, fillColor=t_bg, strokeColor=t_col, strokeWidth=0.8))
            d.add(String(x + box_w / 2, y + 24, b_title, fontName="Helvetica-Bold", fontSize=7.2, textAnchor="middle", fillColor=DARK))
            d.add(String(x + box_w / 2, y + 10, b_sub, fontName="Helvetica", fontSize=6.5, textAnchor="middle", fillColor=MUTED))
            if i < 3:
                ax = x + box_w + 2
                d.add(Line(ax, y + 20, ax + 6, y + 20, strokeColor=DARK, strokeWidth=1))
    return d


def _draw_timeline_diagram(width_pt: float) -> Drawing:
    """Vector W1-W10 timeline diagram matching Section 4.3."""
    h = 128
    d = Drawing(width_pt, h)
    phases = [
        ("W1–W2", "Literature &\nRule Study", "Study LMPC 2011\nDefine 22 rules\nSystem design", BLUE_ACCENT),
        ("W3–W4", "Perception &\nCustom ML", "OpenCV deskew\nTrain MLP & TF-IDF\nLexicon repair", TEAL_ACCENT),
        ("W5–W6", "Rule Engine &\nScoring", "22 validators\nRule 7 calibration\n4-part scoring", AMBER_ACCENT),
        ("W7–W8", "FastAPI &\nReact UI", "RBAC & SQLite\nOCR box viewer\nRemediation tab", RED_ACCENT),
        ("W9–W10", "Testing &\nRefinement", "228+ tests\nDate/MRP fixes\nPaper & report", NAVY),
    ]
    n = len(phases)
    gap = 8
    bw = (width_pt - gap * (n - 1)) / n
    for i, (wk, title, desc, col) in enumerate(phases):
        x = i * (bw + gap)
        d.add(String(x + bw / 2, h - 12, wk, fontName="Helvetica-Bold", fontSize=8.5, textAnchor="middle", fillColor=DARK))
        d.add(Line(x, h - 18, x + bw, h - 18, strokeColor=RULE_GRAY, strokeWidth=1))
        d.add(Rect(x, h - 58, bw, 34, rx=3, ry=3, fillColor=col, strokeColor=col))
        t_lines = title.split("\n")
        d.add(String(x + bw / 2, h - 38, t_lines[0], fontName="Helvetica-Bold", fontSize=7.8, textAnchor="middle", fillColor=colors.white))
        if len(t_lines) > 1:
            d.add(String(x + bw / 2, h - 49, t_lines[1], fontName="Helvetica-Bold", fontSize=7.8, textAnchor="middle", fillColor=colors.white))
        for j, dl in enumerate(desc.split("\n")):
            d.add(String(x + bw / 2, h - 72 - j * 12, f"• {dl}", fontName="Helvetica", fontSize=6.8, textAnchor="middle", fillColor=MUTED))
    return d


def _draw_architecture_diagram(width_pt: float) -> Drawing:
    """Vector two-tier system architecture diagram for Section 11."""
    h = 195
    d = Drawing(width_pt, h)
    d.add(Rect(0, 0, width_pt, h, strokeColor=colors.HexColor("#CBD5E1"), fillColor=colors.white, strokeWidth=1))
    d.add(String(width_pt / 2, h - 15, "MetriGuard AI System Architecture", fontName="Helvetica-Bold", fontSize=11, textAnchor="middle", fillColor=DARK))

    # Presentation layer
    d.add(Rect(14, h - 52, width_pt - 28, 28, rx=4, ry=4, fillColor=LIGHT_BLUE, strokeColor=BLUE_ACCENT))
    d.add(String(width_pt / 2, h - 36, "Presentation Layer: React 19 + TypeScript (Vite, Tailwind CSS, TanStack Query, Recharts)", fontName="Helvetica-Bold", fontSize=8.2, textAnchor="middle", fillColor=NAVY))
    d.add(String(width_pt / 2, h - 47, "Dashboard  |  New Inspection  |  Findings (Passed / Failed / For Review)  |  OCR Overlay  |  Remediation  |  Reports  |  Admin", fontName="Helvetica", fontSize=7, textAnchor="middle", fillColor=MUTED))

    # API layer
    d.add(Rect(14, h - 88, width_pt - 28, 26, rx=4, ry=4, fillColor=LIGHT_TEAL, strokeColor=TEAL_ACCENT))
    d.add(String(width_pt / 2, h - 73, "FastAPI REST Service Layer (Single-Port SPA Serving, Signed HTTP-Only Cookies, RBAC, OpenAPI)", fontName="Helvetica-Bold", fontSize=8.2, textAnchor="middle", fillColor=TEAL_ACCENT))
    d.add(String(width_pt / 2, h - 83, "/api/auth   |   /api/inspections   |   /api/violations   |   /api/reports   |   /api/insights   |   /api/admin", fontName="Helvetica", fontSize=7, textAnchor="middle", fillColor=MUTED))

    # Core modules
    mw = (width_pt - 48) / 3.0
    mods = [
        ("Perception & ML", BLUE_ACCENT, ["OpenCV Preprocessing + M", "Gemini + Groq Fallback", "Custom MLP OCR (2.28 MB)", "Lexicon Repair + 45% Gate"]),
        ("Interpretation", TEAL_ACCENT, ["Regex + Spatial Pairing", "TF-IDF + LogReg (866 KB)", "8-Class Product Classifier", "E-Commerce Cross-Check"]),
        ("Compliance & Reporting", RED_ACCENT, ["22 Rules (lmpc_2011.json)", "Rule 7 Table-I + Scoring", "Original-Image Evidence", "PDF (ReportLab) & DOCX"]),
    ]
    for i, (m_title, m_col, lines) in enumerate(mods):
        x = 14 + i * (mw + 10)
        d.add(Rect(x, h - 156, mw, 58, rx=4, ry=4, fillColor=ROW_ALT, strokeColor=m_col))
        d.add(String(x + mw / 2, h - 109, m_title, fontName="Helvetica-Bold", fontSize=8, textAnchor="middle", fillColor=m_col))
        for j, ln in enumerate(lines):
            d.add(String(x + mw / 2, h - 122 - j * 10, ln, fontName="Helvetica", fontSize=7, textAnchor="middle", fillColor=DARK))

    # Storage layer
    d.add(Rect(14, 10, width_pt - 28, 22, rx=4, ry=4, fillColor=LIGHT_AMBER, strokeColor=AMBER_ACCENT))
    d.add(String(width_pt / 2, 18, "Persistence Layer: SQLite + SQLAlchemy 2.0 (13+ Tables, BLOB Image/Evidence Storage, Immutable Audit Log)", fontName="Helvetica-Bold", fontSize=7.8, textAnchor="middle", fillColor=AMBER_ACCENT))
    return d


def build_report(out_path: Path):
    st = _styles()
    doc = BaseDocTemplate(
        str(out_path), pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=24 * mm, bottomMargin=18 * mm,
        title="MetriGuard AI - Experiential Learning Report",
        author="Team 86 Nexora, RVCE",
    )
    frame_cover = Frame(18 * mm, 16 * mm, doc.width, A4[1] - 32 * mm, id="cover")
    frame_body = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="body")
    doc.addPageTemplates([
        PageTemplate(id="cover", frames=[frame_cover]),
        PageTemplate(id="body", frames=[frame_body], onPage=_content_header),
    ])

    story = []
    # ====================================================================== #
    # COVER PAGE
    # ====================================================================== #
    story.append(Paragraph("RV College of Engineering", st["cover_top"]))
    story.append(Paragraph("Experiential Learning", st["cover_top"]))
    story.append(Paragraph("Report", st["cover_top"]))
    story.append(Paragraph("2026-27", st["cover_year"]))
    story.append(Spacer(1, 8))
    if LOGO_PATH.exists():
        story.append(Image(str(LOGO_PATH), width=28 * mm, height=28 * mm, hAlign="CENTER"))
    story.append(Spacer(1, 8))
    story.append(Paragraph("Title of the Project", st["cover_label"]))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "MetriGuard AI: AI-Assisted Metrology Compliance Inspection System for Packaged Commodities",
        st["cover_title"],
    ))
    story.append(Spacer(1, 14))
    story.append(Paragraph("<b>Theme:</b> SDG-9 – Industry, Innovation and Infrastructure", st["cover_meta"]))
    story.append(Paragraph("<b>Team No:</b> 86 &nbsp;&nbsp;&nbsp;&nbsp; <b>Team Name:</b> Nexora", st["cover_meta"]))
    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>Team Details</b>", ParagraphStyle("tdc", parent=st["cover_meta"], alignment=TA_CENTER)))
    story.append(Spacer(1, 4))

    team_rows = [
        ["1", "1RV24CS040", "Ankush N Borkar"],
        ["2", "1RV24CS034", "Angad Gota B"],
        ["3", "1RV24CY043", "Rajan Kumar Singh"],
        ["4", "1RV24IS047", "Hemanth"],
        ["5", "1RV24IS064", "Laxmikanth Bantanur"],
    ]
    team_tbl = _table(
        ["Sl.No.", "USN", "Name"], team_rows,
        [20 * mm, 55 * mm, 75 * mm], st, center_cols=(0, 1),
    )
    story.append(team_tbl)
    story.append(Spacer(1, 16))
    story.append(Paragraph("<b>Mentor</b>", ParagraphStyle("mc", parent=st["cover_meta"], alignment=TA_CENTER)))
    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>Name:</b> Smriti Srivastava", st["cover_meta"]))
    story.append(Paragraph("<b>Designation:</b> Associate Professor", st["cover_meta"]))
    story.append(Paragraph("<b>Department:</b> CSE &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; <b>Signature</b>", st["cover_meta"]))

    story.append(NextPageTemplate("body"))
    story.append(PageBreak())

    # ====================================================================== #
    # 1. INTRODUCTION
    # ====================================================================== #
    story.append(Paragraph("1. Introduction", st["h1"]))
    story.append(Paragraph(
        "Every packaged commodity sold in India must display mandatory statutory declarations under the "
        "<b>Legal Metrology Act, 2009</b> and the <b>Legal Metrology (Packaged Commodities) Rules, 2011</b>. "
        "These declarations include the manufacturer, packer, or importer name and address, common or generic name, "
        "net quantity in standard units, maximum retail price (MRP) inclusive of all taxes, month and year of "
        "manufacture or packing, best-before or use-by date for perishable goods, consumer care contact details, "
        "and country of origin for imported commodities.", st["body"],
    ))
    story.append(Paragraph("Enforcement officers inspecting retail and e-commerce products are challenged by:", st["body"]))
    for b in [
        "Manual inspection of diverse packaging layouts across high product volumes",
        "Small print, surface curvature, glare, rotation, and low contrast on real photographs",
        "Ambiguity between unreadable labels and genuinely absent declarations",
        "Cross-source inconsistencies between physical packaging and e-commerce listings",
        "Need for verifiable pixel-level evidence before issuing enforcement notices",
    ]:
        story.append(_b(b, st))
    story.append(Paragraph(
        "An automated OCR reading by itself is insufficient: a detected number must be linked to its exact "
        "declaration field, and an unreadable line must never be falsely reported as a missing statutory declaration. "
        "This project develops <b>MetriGuard AI</b>, a full-stack compliance screening system that separates "
        "perception (OCR and learned field models) from deterministic legal rule evaluation, linking every finding "
        "to cropped evidence from the original photograph while keeping the inspecting officer in control.", st["body"],
    ))
    story.append(_hr())

    # ====================================================================== #
    # 2. PROBLEM DEFINITION
    # ====================================================================== #
    story.append(Paragraph("2. Problem Definition", st["h1"]))
    story.append(Paragraph("2.1. Problem Statement", st["h2"]))
    story.append(Paragraph(
        "Existing compliance checks rely on manual reading, while generic OCR tools return raw text without "
        "legal structure or provenance. Legal Metrology inspectors lack a unified screening system that can:", st["body"],
    ))
    for b in [
        "Extract 15+ statutory declarations from multi-angle package photographs with spatial provenance",
        "Evaluate declarations deterministically against versioned Legal Metrology rules",
        "Distinguish genuine non-compliance from poor image quality or uncalibrated font-size estimates",
        "Detect cross-source MRP and quantity discrepancies against e-commerce listings",
        "Present clear Passed, Failed, and For review outcomes with original-image evidence crops",
        "Record officer review decisions and export audit-ready PDF and DOCX reports",
    ]:
        story.append(_b(b, st))
    story.append(Paragraph("The absence of such an integrated system leads to:", st["body"]))
    for b in [
        "Thin inspection coverage across retail shelves and online marketplaces",
        "False-positive violation flags caused by OCR slips or rotated/shifted print blocks",
        "Lack of traceable visual evidence for regulatory review and enforcement records",
    ]:
        story.append(_b(b, st))

    story.append(Paragraph("2.2. Background Information (Literature Review)", st["h2"]))
    lit = [
        ("1. Legal Metrology Act, 2009 & Packaged Commodities Rules, 2011 (G.S.R. 202(E), amended to Feb 2026)", [
            "Defines mandatory declarations (Rules 6, 7, 8, 9, 10, 18) and Table-I minimum character heights.",
            "<b>Relevance:</b> Direct legal foundation for all 22 machine-evaluated rules in MetriGuard AI.",
            "<b>Limitations:</b> Statutory text is not machine-executable without structured encoding.",
        ]),
        ("2. PP-OCR & PP-OCRv3: Practical Ultra-Lightweight OCR Systems (Du et al., 2020; Li et al., 2022)", [
            "Two-stage detection and recognition pipeline with lightweight CPU-friendly models.",
            "<b>Relevance:</b> Integrated as an optional high-accuracy pretrained OCR backend.",
            "<b>Limitations:</b> Outputs raw text boxes without legal field binding or domain repair.",
        ]),
        ("3. An Overview of the Tesseract OCR Engine (Smith, ICDAR 2007)", [
            "Classic open-source OCR engine for clean, horizontally aligned document text.",
            "<b>Relevance:</b> Baseline reference for offline text recognition.",
            "<b>Limitations:</b> Degrades sharply on glossy, curved, or rotated retail packaging.",
        ]),
        ("4. EAST & CRAFT Scene Text Detection (Zhou et al., CVPR 2017; Baek et al., CVPR 2019)", [
            "Deep neural detectors predicting word/character geometry and affinity scores in natural scenes.",
            "<b>Relevance:</b> Motivates bounding-box localisation before field extraction.",
            "<b>Limitations:</b> Heavy GPU-oriented models with no declaration semantics.",
        ]),
        ("5. Differentiable Binarization & CRNN (Liao et al., AAAI 2020; Shi et al., TPAMI 2017)", [
            "Trainable binarization thresholds and sequence-based scene-text recognition.",
            "<b>Relevance:</b> Informs adaptive thresholding and character sequence segmentation.",
            "<b>Limitations:</b> Requires large labelled scene datasets.",
        ]),
        ("6. CLAHE & OpenCV Image Processing (Zuiderveld, 1994; Bradski, 2000)", [
            "Contrast-limited adaptive histogram equalization enhances local contrast without blowing highlights.",
            "<b>Relevance:</b> Core preprocessing step for glossy and shadowed packaging labels.",
            "<b>Limitations:</b> Photometric enhancement alone cannot fix geometric skew or missing scale.",
        ]),
        ("7. FUNSD, SROIE & LayoutLM (Jaume et al., 2019; Huang et al., 2019; Xu et al., KDD 2020)", [
            "Benchmarks and multimodal transformers for form and receipt key-value extraction.",
            "<b>Relevance:</b> Demonstrates the importance of 2D spatial layout alongside text.",
            "<b>Limitations:</b> Transformer models are resource-heavy; MetriGuard uses lightweight spatial pairing + TF-IDF.",
        ]),
        ("8. Term-Weighting & Scikit-Learn (Salton & Buckley, 1988; Pedregosa et al., JMLR 2011)", [
            "TF-IDF feature representations and linear/MLP classifiers for fast CPU inference.",
            "<b>Relevance:</b> Powers our custom offline MLP character OCR and TF-IDF + Logistic Regression retriever.",
            "<b>Limitations:</b> Predictions must be grounded against verbatim OCR text to avoid hallucinations.",
        ]),
        ("9. Rule-Based Systems (Hayes-Roth, Commun. ACM 1985)", [
            "Encodes domain rules as explicit, auditable conditions with traceable firing.",
            "<b>Relevance:</b> Ensures compliance verdicts are deterministic and citable to exact clauses.",
            "<b>Limitations:</b> Requires structured inputs from upstream extraction.",
        ]),
        ("10. Human-AI Interaction & Mixed-Initiative Interfaces (Amershi et al., CHI 2019; Horvitz, 1999; Mosqueira-Rey et al., 2023)", [
            "Recommends surfacing uncertainty, supporting manual correction, and keeping humans in control.",
            "<b>Relevance:</b> Justifies our 45% reliability gate, For review routing, and inspector sign-off.",
            "<b>Limitations:</b> Generic guidelines must be adapted to statutory evidence chains.",
        ]),
    ]
    for title, pts in lit:
        story.append(Paragraph(f"<b>{title}</b>", st["body"]))
        for p in pts:
            story.append(_b(p, st))

    story.append(Paragraph("<b>Synthesis of Literature:</b>", st["body"]))
    for s in [
        "Generic OCR reads characters but does not bind values to statutory provisions.",
        "Heavy document transformers are unnecessary when domain regexes and grounded linear models suffice.",
        "Deterministic rules are essential for legal traceability, while human-in-the-loop gates prevent false accusations.",
    ]:
        story.append(_b(s, st))
    story.append(_hr())

    # ====================================================================== #
    # 3. OBJECTIVES
    # ====================================================================== #
    story.append(Paragraph("3. Objectives", st["h1"]))
    story.append(Paragraph("3.1. Primary Objectives", st["h2"]))
    story.append(Paragraph(
        "To develop an AI-assisted web application that extracts statutory declarations from packaged commodity "
        "photographs, evaluates them against a deterministic Legal Metrology rule engine, and supports "
        "human-in-the-loop inspector verification and reporting.", st["body"],
    ))
    story.append(Paragraph("3.2. Secondary Objectives", st["h2"]))
    for b in [
        "Build an image validation and preprocessing pipeline with reversible affine coordinate tracking",
        "Support multi-engine OCR: online Gemini/Groq vision for live web use plus custom offline scikit-learn models",
        "Extract 15+ statutory declarations using regexes, spatial row/column pairing, and grounded ML gap-filling",
        "Implement 22 deterministic, versioned LMPC 2011 rules with explicit applicability and severity weights",
        "Prevent false non-compliance via a 45% OCR plausibility gate, uncalibrated font-size honesty, and conservative verdict thresholds",
        "Deliver an intuitive React 19 UI with Passed / Failed / For review filters, Remediation Planner, and PDF/DOCX reports",
    ]:
        story.append(_b(b, st))
    story.append(_hr())

    # ====================================================================== #
    # 4. METHODOLOGY
    # ====================================================================== #
    story.append(Paragraph("4. Methodology", st["h1"]))
    story.append(Paragraph(
        "The methodology separates perception from legal decision-making in a three-tier pipeline so that "
        "OCR engines can be swapped without altering any statutory rule.", st["body"],
    ))
    story.append(Paragraph("4.1. Approach", st["h2"]))
    for title, pts in [
        ("1. Perception Layer", [
            "Validates uploads by magic-byte sniffing (up to 10 MB, max 8 images) and decodes via OpenCV.",
            "Preprocesses images (resize ≤ 1600 px, Hough deskew, CLAHE, bilateral denoise) while tracking affine matrix M.",
            "Runs OCR (Gemini vision with Groq fallback, or offline Custom MLP / RapidOCR) and applies domain lexicon repair.",
        ]),
        ("2. Interpretation Layer", [
            "Extracts 15+ declarations using regexes and spatial row/column pairing for rotated or shifted print blocks.",
            "Fills missing fields via grounded TF-IDF + Logistic Regression or grounded Vision fields (verbatim OCR match required).",
            "Classifies products into 8 categories and compares package declarations against e-commerce listings when supplied.",
        ]),
        ("3. Compliance & Delivery Layer", [
            "Evaluates 22 deterministic rules from lmpc_2011.json and computes the 4-component triage score.",
            "Applies the 45% OCR plausibility gate and conservative Non-compliant gating (score ≤ 50 and Critical or ≥ 2 High failures).",
            "Crops original-image evidence via inverse matrix M<sup>-1</sup>, supports officer review, and exports PDF/DOCX reports.",
        ]),
    ]:
        story.append(Paragraph(f"<b>{title}</b>", st["body"]))
        for p in pts:
            story.append(_b(p, st))

    story.append(Spacer(1, 4))
    story.append(_draw_methodology_diagram(doc.width))
    story.append(Paragraph("Methodology flow of MetriGuard AI from image intake to audited report", st["caption"]))

    story.append(Paragraph("4.2. Procedures", st["h2"]))
    phases = [
        ("Phase 1 — Literature Review & Legal Mapping", [
            "Studied the Legal Metrology Act, 2009 and LMPC Rules, 2011 (Rules 6, 7, 8, 9, 10, 18).",
            "Transcribed 22 machine-evaluable rules into a versioned JSON repository (lmpc_2011.json).",
        ]),
        ("Phase 2 — Preprocessing & Custom ML Development", [
            "Implemented reversible OpenCV preprocessing (deskew, CLAHE, affine transform tracking).",
            "Trained char_ocr_mlp.joblib (17,216 synthetic glyphs, 626-d features) and field_retriever.joblib (4,776 lines).",
        ]),
        ("Phase 3 — Extraction, Domain Repair & Date Reconciliation", [
            "Built regex patterns tuned for Indian labels (MRP, Rs./INR, net units, +91/1800 phones, PIN codes).",
            "Added noisy-channel lexicon repair, spatial row/column pairing, and automatic swapped-date reconciliation.",
        ]),
        ("Phase 4 — Deterministic Rule Engine & Scoring", [
            "Implemented 22 fault-isolated validators, Rule 7 Table-I calibration logic, and 4-component weighted scoring.",
            "Added the 45% OCR reliability gate and conservative Non-compliant verdict thresholds.",
        ]),
        ("Phase 5 — FastAPI Backend, React 19 UI & Reporting", [
            "Replaced the initial Streamlit prototype with a two-tier FastAPI + React 19 TypeScript application.",
            "Added Passed/Failed/For review filters, OCR bounding-box overlay, Remediation Planner, and PDF/DOCX exports.",
        ]),
        ("Phase 6 — Testing, Real-Product Benchmarking & Refinement", [
            "Verified with pytest suites (scoring, API, security, E2E) and 183+ Open Food Facts Indian product images.",
            "Refined extraction rules using real retail packs (Oreo, Unibic Cookies, Dark Fantasy, Bingo).",
        ]),
    ]
    for ptitle, ppts in phases:
        story.append(Paragraph(f"<b>{ptitle}</b>", st["body"]))
        for pt in ppts:
            story.append(_b(pt, st))

    story.append(Paragraph("4.3. Timeline", st["h2"]))
    story.append(_draw_timeline_diagram(doc.width))
    story.append(Spacer(1, 6))
    story.append(_hr())

    # ====================================================================== #
    # 5. PROJECT EXECUTION
    # ====================================================================== #
    story.append(Paragraph("5. Project Execution", st["h1"]))
    story.append(Paragraph("5.1 Planning and Design", st["h2"]))
    for b in [
        "Separated perception from legal authority so no ML model can directly declare non-compliance.",
        "Designed a single-port FastAPI + React 19 architecture with signed HTTP-only cookies and 4 RBAC roles.",
        "Standardised the evidence chain: Photograph → OCR Box → Declaration → Rule → Finding → Decision → Report.",
    ]:
        story.append(_b(b, st))

    story.append(Paragraph("5.2 Implementation", st["h2"]))
    impl_subs = [
        ("5.2.1 Image Preprocessing and Quality Assessment", [
            "Images are capped at 1600 px on the longest side, deskewed (0.7°–20°), and enhanced with CLAHE + bilateral filtering.",
            "Quality metrics combine Laplacian variance (sharpness), RMS contrast, brightness, and skew.",
        ]),
        ("5.2.2 Multi-Engine OCR and Domain Repair", [
            "Live web inspections default to Gemini vision (gemini-3.5-flash-lite) with automatic Groq fallback (qwen/qwen3.8-27b).",
            "Offline paths use CustomMlOcrEngine (2.28 MB MLP, 94.53% validation accuracy) or optional RapidOCR.",
            "Domain-lexicon repair fixes metrology OCR slips (e.g., 'Net Quantiw' → 'Net Quantity') while leaving brands and numbers untouched.",
        ]),
        ("5.2.3 Grounded Extraction and Spatial Pairing", [
            "Spatial pairing aligns stacked labels with shifted value columns (e.g., PKD./Use By next to MRP/USP blocks).",
            "Guards prevent street names ('100 Feet Road') and nutrition rows ('Sugars 28 g') from triggering false units or prices.",
            "Inverted dates (Best Before < Manufacture Date) are automatically interchanged and routed to For review.",
        ]),
        ("5.2.4 Deterministic Rule Engine and Scoring", [
            "22 rules in lmpc_2011.json evaluate Identity, Quantity, Date, Price, Consumer Care, Readability, Presentation, Placement, and E-Commerce.",
            "Triage score: S = 0.40C + 0.25V + 0.20Q + 0.15K − P, with REVIEW_CREDIT = 0.5.",
            "Non-compliant requires S ≤ 50 and either ≥ 1 Critical failure or ≥ 2 High failures; all other failures route to Review required.",
        ]),
        ("5.2.5 Review Queue, Remediation Planner and Reporting", [
            "Inspectors filter findings by All findings, Passed, Failed, and For review, and record Confirmed/Dismissed/Field-verification decisions.",
            "The Remediation Planner simulates live score gains and drafts compliant declaration text; PDF and DOCX reports embed original-image crops.",
        ]),
    ]
    for stitle, spts in impl_subs:
        story.append(Paragraph(f"<b>{stitle}</b>", st["body"]))
        for pt in spts:
            story.append(_b(pt, st))
    story.append(_hr())

    # ====================================================================== #
    # 6. TOOLS AND TECHNIQUES USED
    # ====================================================================== #
    story.append(Paragraph("6. Tools and Techniques Used", st["h1"]))
    story.append(Paragraph("6.1 Tools", st["h2"]))
    tools = [
        ("Python 3.14, FastAPI & Uvicorn", "Core backend language, typed REST API, OpenAPI docs (/api/docs), and SPA serving."),
        ("React 19, TypeScript, Vite, Tailwind CSS & Recharts", "Interactive frontend UI, OCR box overlays, findings filters, and analytics charts."),
        ("OpenCV, Pillow & NumPy", "Image decoding, CLAHE enhancement, Hough deskewing, affine transforms, and evidence cropping."),
        ("scikit-learn (MLPClassifier, TF-IDF + LogisticRegression)", "Custom offline character OCR (char_ocr_mlp.joblib) and field retriever (field_retriever.joblib)."),
        ("Gemini Vision & Groq APIs (plus optional RapidOCR)", "Online multi-modal label transcription with automatic fallback."),
        ("SQLite & SQLAlchemy 2.0", "13+ table persistence including BLOB storage for original photographs and evidence crops."),
        ("bcrypt & Starlette SessionMiddleware", "Per-password salted hashing and signed HTTP-only session cookies with RBAC."),
        ("ReportLab, python-docx & pytest", "PDF/DOCX report generation and automated unit, API, and end-to-end testing."),
    ]
    for tname, tdesc in tools:
        story.append(_b(f"<b>{tname}:</b> {tdesc}", st))

    story.append(Paragraph("6.2 Techniques", st["h2"]))
    techs = [
        ("Reversible Affine Coordinate Tracking", "Maps processed OCR bounding boxes back to untouched original photograph pixels."),
        ("Noisy-Channel Lexicon Repair", "Weighted Levenshtein distance over a closed Legal Metrology vocabulary."),
        ("Grounded Extraction & Verbatim Guard", "ML/Vision proposals are accepted only when traceable verbatim in OCR text."),
        ("Reliability & Severity Gating", "45% OCR plausibility gate and score ≤ 50 + severity thresholds prevent false accusations."),
        ("Deterministic Rule Evaluation", "Fault-isolated validators linked to versioned statutory clauses."),
    ]
    for tname, tdesc in techs:
        story.append(_b(f"<b>{tname}:</b> {tdesc}", st))
    story.append(_hr())

    # ====================================================================== #
    # 7. PARTIAL RESULTS
    # ====================================================================== #
    story.append(Paragraph("7. Partial Results", st["h1"]))
    story.append(Paragraph("7.1 Initial Findings", st["h2"]))
    for b in [
        "Initial Streamlit prototype demonstrated end-to-end rule checking but lacked interactive OCR box overlays and live remediation.",
        "Purely linear y-coordinate sorting scrambled reading order on 90°-rotated retail packaging labels.",
        "Unconstrained regexes misclassified street names ('100 Feet Road') as non-standard units and nutrition values ('Sugars 28 g') as prices.",
        "Single MEDIUM failures initially triggered Non-compliant verdicts even when overall scores exceeded 70/100.",
    ]:
        story.append(_b(b, st))

    story.append(Paragraph("7.2 Iterative Improvements", st["h2"]))
    for b in [
        "Migrated to FastAPI + React 19 TypeScript with single-port serving, OCR bounding-box overlays, and Passed/Failed/For review filters.",
        "Tightened Non-compliant gating to require score ≤ 50 and Critical or ≥ 2 High failures, routing borderline cases to Review required.",
        "Added spatial row/column pairing, shifted date-column alignment, and automatic swapped-date reconciliation.",
        "Added word-boundary rupee prefixes, nutrition/street-name guards, spaced PIN/phone matching, and explicit Assessment labels in PDF/DOCX reports.",
    ]:
        story.append(_b(b, st))
    story.append(_hr())

    # ====================================================================== #
    # 8. RESULTS AND DISCUSSION
    # ====================================================================== #
    story.append(Paragraph("8. Results and Discussion", st["h1"]))
    story.append(Paragraph("8.1 Final Results", st["h2"]))
    story.append(Paragraph(
        "The five standard demonstration scenarios were evaluated through the live pipeline, alongside real-world "
        "retail product photographs (Open Food Facts and field captures):", st["body"],
    ))
    story.append(_table(
        ["No.", "Scenario", "Score", "Verdict", "Key Outcome"],
        [
            ["1", "Compliant food label", "97.3", "Compliant / Review", "All mandatory declarations extracted; 0 failures"],
            ["2", "Missing declarations", "10.9", "Non-compliant", "5 failures: 2 Critical (LM-PC-001, 009), 3 High"],
            ["3", "Fine print, low contrast", "79.6", "Review / Inconclusive", "Uncalibrated font size referred to field check"],
            ["4", "E-commerce mismatch", "68.4", "Review required", "2 High MRP mismatches (Rs. 549 vs Rs. 599); score > 50"],
            ["5", "Imported commodity", "97.3", "Compliant / Review", "Import rules (Country of Origin, Importer) applied"],
        ],
        [10 * mm, 40 * mm, 16 * mm, 34 * mm, 74 * mm], st, center_cols=(0, 2),
    ))
    story.append(Paragraph("Table 1. Recorded pipeline outputs across the five standard scenarios", st["caption"]))

    story.append(_table(
        ["Verification Category", "Recorded Result", "Scope Covered"],
        [
            ["Custom MLP Character OCR", "94.53% val accuracy", "17,216 synthetic glyphs, 79 classes, 626-d features (2.28 MB)"],
            ["Custom Field Retriever", "100.00% val accuracy", "4,776 synthetic & noisy lines, TF-IDF + LogReg (866 KB)"],
            ["Compliance Scoring & Verdicts", "31 / 31 passed", "Component weights, Rule 7 Table-I, score ≤ 50 & severity gates"],
            ["REST API & RBAC Security", "21 / 21 passed", "Signed cookies, role permissions, upload validation, simulator"],
            ["Extraction, MRP, Rules & Gemini", "113 tests passed", "Rotated/shifted dates, street/nutrition guards, fallback engine"],
            ["End-to-End & Frontend Build", "Passed (0 errors)", "Upload → OCR → Rules → PDF/DOCX export; Vite ~400 kB JS"],
        ],
        [46 * mm, 34 * mm, 94 * mm], st, center_cols=(1,),
    ))
    story.append(Paragraph("Table 2. Automated verification and ML model evaluation summary", st["caption"]))

    story.append(Paragraph("8.2 Discussion", st["h2"]))
    for b in [
        "Separating perception from deterministic rule evaluation makes every finding inspectable: an officer can immediately distinguish an OCR misread from a genuine labelling omission.",
        "Real-world testing on retail packs (Oreo, Unibic Cookies, Dark Fantasy, Parle-G) showed that layout-aware spatial pairing and date-order reconciliation are essential when inkjet dates are shifted relative to pre-printed labels.",
        "Conservative verdict thresholds and the 45% reliability gate prevent high-scoring or poorly photographed labels from being falsely marked Non-compliant.",
        "Limitations remain: physical font height requires user calibration, online engines transmit images externally, and the ruleset requires periodic updates as LMPC amendments take effect.",
    ]:
        story.append(_b(b, st))
    story.append(_hr())

    # ====================================================================== #
    # 9. PROTOTYPE (SOFTWARE)
    # ====================================================================== #
    story.append(Paragraph("9. Prototype (Software)", st["h1"]))
    story.append(Paragraph("9.1 Prototype Description", st["h2"]))
    story.append(Paragraph(
        "The prototype is a single-port FastAPI + React 19 web application for automated Legal Metrology screening "
        "and officer review. Key capabilities include:", st["body"],
    ))
    for b in [
        "Multi-image upload (up to 8 photos), live camera capture, 5 demo scenarios, and 183+ Open Food Facts products",
        "Default Gemini vision transcription with automatic Groq fallback (plus offline custom ML / RapidOCR support)",
        "Verdict panel with clickable Passed, Failed, and For review filters and 4-component score breakdown",
        "Interactive OCR Evidence Viewer with bounding-box hover highlights and raw-vs-repaired text comparison",
        "Remediation Planner with live what-if re-scoring and downloadable compliant declaration blocks",
        "PDF and editable DOCX report generation with cropped evidence and officer signature blocks",
    ]:
        story.append(_b(b, st))

    story.append(Paragraph("9.2 Development Process", st["h2"]))
    story.append(Paragraph(
        "Built modularly across perception, interpretation, compliance, reporting, and API layers. The initial "
        "Streamlit interface was replaced with React 19 + TypeScript so inspectors could use interactive bounding-box "
        "overlays, live remediation simulation, and filterable findings queues.", st["body"],
    ))
    story.append(Paragraph("9.3 Testing and Validation", st["h2"]))
    story.append(Paragraph(
        "Validated through 113+ targeted unit/API/extraction tests, full end-to-end PDF/DOCX export tests, "
        "TypeScript/Vite production builds, and live inspections of real Indian packaged food labels.", st["body"],
    ))
    story.append(_hr())

    # ====================================================================== #
    # 10. CONCLUSION
    # ====================================================================== #
    story.append(Paragraph("10. Conclusion", st["h1"]))
    story.append(Paragraph("10.1 Summary", st["h2"]))
    for b in [
        "MetriGuard AI integrates image preprocessing, multi-engine OCR, grounded declaration extraction, a 22-rule deterministic engine, and human-in-the-loop review in one web application.",
        "Offline custom ML models (94.53% glyph MLP, TF-IDF + LogReg retriever) and online Gemini/Groq vision engines operate cleanly without altering statutory rule logic.",
        "Conservative Non-compliant gating, shifted date-column alignment, and explicit Passed / Failed / For review labels make screening transparent and practical for enforcement officers.",
    ]:
        story.append(_b(b, st))

    story.append(Paragraph("10.2 Personal Reflection", st["h2"]))
    for b in [
        "Gained hands-on experience combining computer vision, NLP/ML, deterministic rule engines, and full-stack web engineering for an Indian regulatory domain.",
        "Learned that real-world packaging layouts (rotated text, shifted inkjet dates, street numbers in addresses) require careful spatial heuristics and defensive validation.",
        "Reinforced the importance of human-in-the-loop design: automated tools should surface verifiable evidence and defer ambiguous cases to qualified officers.",
    ]:
        story.append(_b(b, st))
    story.append(_hr())
    story.append(PageBreak())

    # ====================================================================== #
    # 11. VISUALS
    # ====================================================================== #
    story.append(Paragraph("11. Visuals:", st["h1"]))
    story.append(_draw_architecture_diagram(doc.width))
    story.append(Paragraph("Figure 1. Two-tier System Architecture of MetriGuard AI", st["caption"]))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "<b>Key Interface Views Implemented in the Web Client:</b> "
        "(1) <b>Dashboard &amp; Analytics</b> displaying 90-day inspection trends, verdict distributions, and manufacturer risk-targeting queues; "
        "(2) <b>Inspection Detail</b> featuring the compliance score dial, clickable Passed / Failed / For review filters, OCR bounding-box overlay, and live Remediation Planner; and "
        "(3) <b>PDF / DOCX Reports</b> embedding original-image evidence crops and rule-by-rule assessments.", st["body"],
    ))
    story.append(_hr())

    # ====================================================================== #
    # 12. OUTCOME OF THE WORK
    # ====================================================================== #
    story.append(Paragraph("12. Outcome of the work:", st["h1"]))
    outcomes = [
        ("End-to-End Compliance Screening Platform", [
            "Delivered a working FastAPI + React 19 web application covering upload, OCR, 22-rule evaluation, review, and reporting.",
            "Supports 4 RBAC roles with signed session cookies and an immutable SQLite audit trail.",
        ]),
        ("Custom Offline ML & Multi-Engine OCR", [
            "Trained char_ocr_mlp.joblib (94.53% val accuracy) and field_retriever.joblib from scratch in scikit-learn.",
            "Integrated Gemini vision with automatic Groq fallback for robust real-world label reading.",
        ]),
        ("Honest, Explainable Verdict Gating", [
            "45% OCR plausibility gate, uncalibrated font-size deferral, and tightened Non-compliant criteria reduce false accusations.",
            "Explicit Passed / Failed / For review badges in both the UI and PDF/DOCX reports improve clarity for inspectors.",
        ]),
        ("Academic and Societal Impact", [
            "Forms the basis of an IEEE-format research paper authored by the team and mentor.",
            "Supports SDG-9 (Industry, Innovation and Infrastructure) and transparent consumer protection under Indian Legal Metrology law.",
        ]),
    ]
    for otitle, opts in outcomes:
        story.append(Paragraph(f"<b>{otitle}</b>", st["body"]))
        for pt in opts:
            story.append(_b(pt, st))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Generated {out_path}")


if __name__ == "__main__":
    build_report(OUT_PDF)
