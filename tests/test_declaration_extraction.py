"""Structured declaration extraction from OCR text."""

from __future__ import annotations

import pytest

from metriguard.core.enums import DeclarationField as DF, ExtractionSource
from metriguard.interpretation.extractor import extract_declarations

COMPLETE_LABEL = [
    "NUTRIWAVE OATS",
    "Generic Name: Rolled Oats",
    "Net Quantity: 500 g",
    "Maximum Retail Price: Rs. 249.00",
    "(inclusive of all taxes)",
    "Manufactured by: NutriWave Foods Pvt Ltd",
    "Plot 14, MIDC Industrial Estate, Pune, Maharashtra 411019",
    "Mfg Date: 03/2026",
    "Consumer Care: care@nutriwave.in | 1800-123-4567",
    "Country of Origin: India",
]


def test_extracts_all_core_declarations(pages_factory):
    result = extract_declarations(pages_factory(COMPLETE_LABEL))

    assert result.value_of(DF.GENERIC_NAME) == "Rolled Oats"
    assert result.value_of(DF.NET_QUANTITY) == "500 g"
    assert result.value_of(DF.RETAIL_SALE_PRICE) == "₹249.00"
    assert result.value_of(DF.MANUFACTURER_NAME) == "NutriWave Foods Pvt Ltd"
    assert result.value_of(DF.COUNTRY_OF_ORIGIN) == "India"
    assert result.value_of(DF.MANUFACTURE_DATE) == "03/2026"
    assert "care@nutriwave.in" in result.value_of(DF.CONSUMER_CARE)
    assert result.mrp_inclusive_of_taxes is True


def test_every_value_traces_back_to_its_ocr_box(pages_factory):
    """Provenance is what makes the evidence chain real, not decorative."""
    result = extract_declarations(pages_factory(COMPLETE_LABEL))

    for field in (DF.NET_QUANTITY, DF.RETAIL_SALE_PRICE, DF.MANUFACTURER_NAME):
        candidate = result.get(field)
        assert candidate is not None
        assert candidate.ref is not None, f"{field} lost its source reference"
        assert candidate.ref.image_key == "front"
        assert candidate.ref.bbox[2] > candidate.ref.bbox[0]
        assert candidate.source is ExtractionSource.REGEX


def test_manufacture_date_is_not_mistaken_for_a_manufacturer(pages_factory):
    """Regression: 'Mfg Date: 03/2026' once matched the manufacturer pattern."""
    result = extract_declarations(pages_factory(COMPLETE_LABEL))

    manufacturer = result.value_of(DF.MANUFACTURER_NAME)
    assert "03/2026" not in manufacturer
    assert "Date" not in manufacturer


def test_address_attaches_to_the_correct_entity(pages_factory):
    result = extract_declarations(pages_factory(COMPLETE_LABEL))
    address = result.value_of(DF.MANUFACTURER_ADDRESS)
    assert "MIDC" in address and "411019" in address


def test_missing_declarations_are_absent_not_fabricated(pages_factory):
    sparse = ["CRISPO SNACK MIX", "Net Quantity: 200 g", "Manufactured by: Crispo Foods"]
    result = extract_declarations(pages_factory(sparse))

    assert result.has(DF.NET_QUANTITY)
    assert not result.has(DF.RETAIL_SALE_PRICE)
    assert not result.has(DF.CONSUMER_CARE)
    assert not result.has(DF.MANUFACTURE_DATE)


def test_importer_takes_priority_over_manufacturer_pattern(pages_factory):
    result = extract_declarations(pages_factory([
        "ALPINE SWISS WAFERS",
        "Imported by: Continental Gourmet Imports Pvt Ltd",
        "Warehouse 22, Andheri East, Mumbai, Maharashtra 400059",
        "Country of Origin: Switzerland",
    ]))
    assert result.value_of(DF.IMPORTER_NAME) == "Continental Gourmet Imports Pvt Ltd"
    assert result.value_of(DF.COUNTRY_OF_ORIGIN) == "Switzerland"


@pytest.mark.parametrize(
    "line,expected",
    [
        ("Net Quantity: 500 g", "500 g"),
        ("Net Wt. 1.5 kg", "1.5 kg"),
        ("Net Vol: 750 ml", "750 ml"),
        ("Net Content: 2 L", "2 l"),
        ("NET QUANTITY 250GM", "250 g"),
    ],
)
def test_net_quantity_unit_spellings(pages_factory, line, expected):
    result = extract_declarations(pages_factory(["BRAND", line]))
    assert result.value_of(DF.NET_QUANTITY) == expected


def test_consumer_care_requires_an_actual_contact_channel(pages_factory):
    """The words 'Consumer Care' alone do not satisfy Rule 6(2)."""
    words_only = extract_declarations(pages_factory(["BRAND", "Consumer Care"]))
    assert not words_only.has(DF.CONSUMER_CARE)

    with_email = extract_declarations(
        pages_factory(["BRAND", "Consumer Care: help@example.in"])
    )
    assert with_email.has(DF.CONSUMER_CARE)


def test_ocr_text_from_a_real_image_extracts_correctly(compliant_pages):
    """End-to-end through genuine OCR, not synthetic boxes."""
    result = extract_declarations(compliant_pages)

    assert result.has(DF.NET_QUANTITY)
    assert result.has(DF.RETAIL_SALE_PRICE)
    assert result.has(DF.MANUFACTURER_NAME)
    assert result.has(DF.CONSUMER_CARE)
    assert result.get(DF.RETAIL_SALE_PRICE).confidence > 0.7


def test_devanagari_script_is_detected(pages_factory):
    result = extract_declarations(pages_factory([
        "उत्पाद", "Net Quantity: 100 g", "अधिकतम खुदरा मूल्य",
    ]))
    assert "Devanagari" in result.scripts
    assert "Latin" in result.scripts


def test_swapped_dates_are_interchanged_and_routed_to_review():
    from metriguard.compliance.validators import validate_best_before
    from metriguard.core.enums import CheckResult as CR
    from metriguard.interpretation.extractor import PageOcr
    from metriguard.perception.ocr_engine import OcrBox
    from .helpers import build_context

    boxes = [
        OcrBox(text="Mfg Date: 27/08/27", confidence=0.95, polygon=[[40, 40], [300, 40], [300, 70], [40, 70]],
               bbox=(40, 40, 300, 70), char_height_px=30.0, line_index=0),
        OcrBox(text="Use By: 28/09/26", confidence=0.95, polygon=[[40, 90], [300, 90], [300, 120], [40, 120]],
               bbox=(40, 90, 300, 120), char_height_px=30.0, line_index=1),
    ]
    pages = [PageOcr(image_key="front", category="FRONT", boxes=boxes)]
    result = extract_declarations(pages)

    assert result.dates_interchanged is True
    assert result.value_of(DF.MANUFACTURE_DATE) == "28/09/26"
    assert result.value_of(DF.BEST_BEFORE) == "27/08/27"

    ctx = build_context(pages)
    outcome = validate_best_before(ctx)
    assert outcome.result is CR.REQUIRES_HUMAN_REVIEW


def test_rotated_tabular_labels_do_not_bleed_across_columns_or_distant_boxes():
    from metriguard.interpretation.extractor import PageOcr
    from metriguard.perception.ocr_engine import OcrBox

    boxes = [
        OcrBox(text="PKD. CODE", confidence=0.95, polygon=[[326, 339], [347, 339], [347, 423], [326, 423]],
               bbox=(326, 339, 347, 423), char_height_px=84.0, line_index=0),
        OcrBox(text="MRP. Rs.", confidence=0.95, polygon=[[220, 360], [249, 360], [249, 439], [220, 439]],
               bbox=(220, 360, 249, 439), char_height_px=79.0, line_index=1),
        OcrBox(text="USE BY", confidence=0.95, polygon=[[273, 376], [300, 376], [300, 439], [273, 439]],
               bbox=(273, 376, 300, 439), char_height_px=63.0, line_index=2),
        OcrBox(text="BO", confidence=0.95, polygon=[[1018, 409], [1059, 409], [1059, 551], [1018, 551]],
               bbox=(1018, 409, 1059, 551), char_height_px=142.0, line_index=3),
        OcrBox(text="28/09/26, P60928 B10", confidence=0.95, polygon=[[286, 460], [353, 460], [353, 695], [286, 695]],
               bbox=(286, 460, 353, 695), char_height_px=235.0, line_index=4),
        OcrBox(text="27/08/27", confidence=0.95, polygon=[[270, 462], [302, 462], [302, 679], [270, 679]],
               bbox=(270, 462, 302, 679), char_height_px=217.0, line_index=5),
        OcrBox(text="144.00 Rs. 0.31 Per g", confidence=0.95, polygon=[[267, 526], [314, 526], [314, 696], [267, 696]],
               bbox=(267, 526, 314, 696), char_height_px=170.0, line_index=6),
    ]
    res = extract_declarations([PageOcr(image_key="back", category="BACK", boxes=boxes)])
    assert res.value_of(DF.BEST_BEFORE) == "27/08/27"
    assert "28/09/26" in res.value_of(DF.MANUFACTURE_DATE)
    assert res.value_of(DF.RETAIL_SALE_PRICE) == "₹144.00"


def test_address_feet_road_sugars_and_spaced_phone_extraction(pages_factory):
    pages = pages_factory([
        "UNIBIC COOKIES",
        "Marketed by: Unibic Foods, 100 Feet Road, Indiranagar, Bengaluru-560038",
        "Total Sugars 28 g, Added Sugars 26.5 g, Sodium 213 mg",
        "Email: consumercare@unibicfoods.com",
        "Tel. No. +91 96061 22221",
        "MRP Rs. 125.00",
        "Net Weight: 485 g",
    ])
    res = extract_declarations(pages)
    assert res.nonstandard_quantities == []
    assert [c.value for c in res.price_candidates] == ["₹125.00"]
    assert res.value_of(DF.CONSUMER_CARE) == "consumercare@unibicfoods.com | +91 96061 22221"
