"""Deterministic validators, one per rule in the LMPC ruleset.

Each validator is a pure function ``(EvaluationContext) -> CheckOutcome``.
They are registered by name in :data:`VALIDATORS` and referenced from the rule
JSON, so legal logic never leaks into the UI.

Guiding principle: when automated determination is unreliable, return
``REQUIRES_HUMAN_REVIEW`` rather than asserting non-compliance.
"""

from __future__ import annotations

import re
from datetime import date

from ..core.enums import CheckResult as CR
from ..core.enums import DeclarationField as DF
from ..core.enums import Severity
from ..interpretation import patterns as P
from ..vision.font_analysis import FontVerdict
from .context import CheckOutcome, EvaluationContext, EvidenceRef

#: Below this extraction confidence a "present" value is not trusted outright.
LOW_CONFIDENCE = 0.55
#: Region contrast below this is treated as a possible Rule 9(1)(b) concern.
LOW_CONTRAST = 35.0
#: A manufacture date further ahead than this is implausible, not just odd.
FUTURE_DATE_TOLERANCE_DAYS = 45


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _missing(field: DF, expected: str, reason: str) -> CheckOutcome:
    return CheckOutcome(
        result=CR.FAIL, field=field, expected=expected, detected="Not found",
        reason=reason, confidence=0.85,
    )


def _present(
    ctx: EvaluationContext, field: DF, expected: str, caption: str, reason: str = ""
) -> CheckOutcome:
    value = ctx.value(field)
    conf = ctx.confidence(field)
    result = CR.REQUIRES_HUMAN_REVIEW if conf < LOW_CONFIDENCE else CR.PASS
    default_reason = (
        f"{field.label} was detected but with low extraction confidence "
        f"({conf:.0%}); confirm the value against the package."
        if result is CR.REQUIRES_HUMAN_REVIEW
        else f"{field.label} is declared on the package."
    )
    return CheckOutcome(
        result=result, field=field, expected=expected, detected=value,
        reason=reason or default_reason, confidence=conf,
        evidence=ctx.evidence_for(field, caption),
    )


def _first_present(ctx: EvaluationContext, fields: tuple[DF, ...]) -> DF | None:
    for f in fields:
        if ctx.has(f):
            return f
    return None


def _evidence_for_measured_text(ctx: EvaluationContext, text: str) -> list[EvidenceRef]:
    """Find the declaration field whose extracted region produced ``text``.

    Font measurements are taken from OCR boxes, so mapping back to the owning
    field lets a geometry finding still show the inspector real pixels.
    """
    for f in (DF.RETAIL_SALE_PRICE, DF.NET_QUANTITY):
        cand = ctx.extraction.get(f)
        if cand and cand.ref and cand.ref.raw_text == text:
            return ctx.evidence_for(f, f"Character height measured on this declaration")
    return []


# --------------------------------------------------------------------------- #
# LM-PC-001 / 002 - manufacturer, packer, importer identity
# --------------------------------------------------------------------------- #
def validate_manufacturer_present(ctx: EvaluationContext) -> CheckOutcome:
    expected = "Name and complete address of the manufacturer (and packer, if different)."
    name_field = _first_present(ctx, (DF.MANUFACTURER_NAME, DF.PACKER_NAME))

    if name_field is None:
        # For an imported package, Rule 6(1)(a) is satisfied by the importer's
        # name and address, which LM-PC-002 assesses separately. Failing this
        # rule as well would double-count a single requirement.
        if ctx.classification.is_imported and ctx.has(DF.IMPORTER_NAME):
            return CheckOutcome(
                result=CR.PASS, field=DF.IMPORTER_NAME, expected=expected,
                detected=f"Importer declared: {ctx.value(DF.IMPORTER_NAME)}",
                reason=(
                    "No domestic manufacturer or packer is declared, but the package "
                    "presents as imported and declares an importer. For imported "
                    "packages Rule 6(1)(a) requires the name and address of the "
                    "importer, which is assessed under LM-PC-002."
                ),
                confidence=ctx.confidence(DF.IMPORTER_NAME),
                evidence=ctx.evidence_for(DF.IMPORTER_NAME, "Importer declaration"),
            )
        return _missing(
            DF.MANUFACTURER_NAME, expected,
            "No manufacturer or packer name was detected on the package. Rule 6(1)(a) "
            "requires the name and address of the manufacturer, or of the manufacturer "
            "and packer where they differ.",
        )

    addr_field = (
        DF.MANUFACTURER_ADDRESS if name_field is DF.MANUFACTURER_NAME else DF.PACKER_ADDRESS
    )
    outcome = _present(ctx, name_field, expected, "Manufacturer / packer declaration")

    if not ctx.has(addr_field):
        return CheckOutcome(
            result=CR.FAIL, field=addr_field, expected=expected,
            detected=f"{ctx.value(name_field)} (address not detected)",
            reason=(
                f"The name '{ctx.value(name_field)}' was detected but no accompanying "
                "postal address could be found. Rule 6(1)(a) read with Rule 10(1) "
                "requires the complete address."
            ),
            confidence=0.72,
            evidence=ctx.evidence_for(name_field, "Name detected without an address"),
        )

    address = ctx.value(addr_field)
    # A complete Indian postal address almost always carries a 6-digit PIN.
    if not re.search(r"\b\d{6}\b", address):
        outcome.result = CR.REQUIRES_HUMAN_REVIEW
        outcome.reason = (
            f"Manufacturer/packer details were detected ('{ctx.value(name_field)}', "
            f"'{address}') but no 6-digit PIN code is present, so the address may be "
            "incomplete. Verify against the physical package."
        )
        outcome.confidence = 0.60
    outcome.detected = f"{ctx.value(name_field)} — {address}"
    return outcome


def validate_importer_present(ctx: EvaluationContext) -> CheckOutcome:
    expected = "Name and complete address of the importer."
    if not ctx.has(DF.IMPORTER_NAME):
        return CheckOutcome(
            result=CR.FAIL, field=DF.IMPORTER_NAME, expected=expected,
            detected="Not found",
            reason=(
                "The package presents as imported but no importer name was detected. "
                "Rule 6(1)(a) requires the name and address of the importer for any "
                "imported package."
            ),
            confidence=0.80,
            details={"import_evidence": ctx.classification.import_evidence},
        )
    outcome = _present(ctx, DF.IMPORTER_NAME, expected, "Importer declaration")
    if not ctx.has(DF.IMPORTER_ADDRESS):
        outcome.result = CR.REQUIRES_HUMAN_REVIEW
        outcome.reason = (
            f"Importer name '{ctx.value(DF.IMPORTER_NAME)}' was detected but no "
            "accompanying address was found. Confirm the complete address on the package."
        )
        outcome.confidence = 0.65
    return outcome


def validate_country_of_origin(ctx: EvaluationContext) -> CheckOutcome:
    expected = "Name of the country of origin, manufacture or assembly."
    if not ctx.has(DF.COUNTRY_OF_ORIGIN):
        return _missing(
            DF.COUNTRY_OF_ORIGIN, expected,
            "The package presents as imported but no country of origin declaration was "
            "detected, as required by Rule 6(1)(aa).",
        )
    return _present(ctx, DF.COUNTRY_OF_ORIGIN, expected, "Country of origin declaration")


# --------------------------------------------------------------------------- #
# LM-PC-004 - generic name
# --------------------------------------------------------------------------- #
def validate_generic_name(ctx: EvaluationContext) -> CheckOutcome:
    expected = "The common or generic name of the commodity."
    if ctx.has(DF.GENERIC_NAME):
        return _present(ctx, DF.GENERIC_NAME, expected, "Generic name declaration")

    if ctx.has(DF.BRAND_NAME):
        return CheckOutcome(
            result=CR.REQUIRES_HUMAN_REVIEW, field=DF.GENERIC_NAME, expected=expected,
            detected=f"Brand name only: '{ctx.value(DF.BRAND_NAME)}'",
            reason=(
                "Only a brand name was detected. Rule 6(1)(b) requires the common or "
                "generic name of the commodity. Confirm whether a generic description "
                "appears elsewhere on the package."
            ),
            confidence=0.62,
            evidence=ctx.evidence_for(DF.BRAND_NAME, "Brand name detected"),
        )

    return _missing(
        DF.GENERIC_NAME, expected,
        "No common or generic name of the commodity was detected, as required by "
        "Rule 6(1)(b).",
    )


# --------------------------------------------------------------------------- #
# LM-PC-005 / 006 - net quantity
# --------------------------------------------------------------------------- #
def validate_net_quantity_present(ctx: EvaluationContext) -> CheckOutcome:
    expected = "Net quantity in the standard unit of weight or measure, or by number."
    if not ctx.has(DF.NET_QUANTITY):
        if ctx.extraction.nonstandard_quantities:
            found = ctx.extraction.nonstandard_quantities[0]
            return CheckOutcome(
                result=CR.FAIL, field=DF.NET_QUANTITY, expected=expected,
                detected=found.value,
                reason=(
                    f"The only quantity detected ('{found.value}') does not use a "
                    "standard unit of weight or measure as required by Rule 6(1)(c)."
                ),
                confidence=0.78,
                evidence=[e for e in [EvidenceRef.from_source(found.ref, "Non-standard unit")] if e],
            )
        return _missing(
            DF.NET_QUANTITY, expected,
            "No net quantity declaration was detected, as required by Rule 6(1)(c).",
        )

    outcome = _present(ctx, DF.NET_QUANTITY, expected, "Net quantity declaration")

    # A zero or absurd magnitude is a malformed declaration, not a valid one.
    m = P.RE_QUANTITY_BARE.search(ctx.value(DF.NET_QUANTITY))
    if m:
        amount = P.normalize_number(m["amount"])
        if amount is not None and amount <= 0:
            outcome.result = CR.FAIL
            outcome.reason = (
                f"The net quantity was read as '{ctx.value(DF.NET_QUANTITY)}', which is "
                "not a valid quantity."
            )
            outcome.confidence = 0.80
    return outcome


def validate_net_quantity_units(ctx: EvaluationContext) -> CheckOutcome:
    expected = "Standard units only: mg, g, kg, ml, l, mm, cm, m, or number."
    value = ctx.value(DF.NET_QUANTITY)

    if ctx.extraction.nonstandard_quantities:
        found = ctx.extraction.nonstandard_quantities[0]
        return CheckOutcome(
            result=CR.FAIL, field=DF.NET_QUANTITY, expected=expected,
            detected=found.value,
            reason=(
                f"A non-standard unit was detected in '{found.value}'. Rule 6(1)(c) "
                "requires the net quantity to be declared in standard units of weight "
                "or measure."
            ),
            confidence=0.82,
            evidence=[e for e in [EvidenceRef.from_source(found.ref, "Non-standard unit")] if e],
        )

    m = P.RE_QUANTITY_BARE.search(value)
    unit = P.canonical_unit(m["unit"]) if m else None
    if unit is None:
        return CheckOutcome(
            result=CR.REQUIRES_HUMAN_REVIEW, field=DF.NET_QUANTITY, expected=expected,
            detected=value or "Not parsed",
            reason=(
                "The unit of the net quantity declaration could not be parsed reliably. "
                "Verify the declared unit against the package."
            ),
            confidence=0.50,
            evidence=ctx.evidence_for(DF.NET_QUANTITY, "Net quantity declaration"),
        )

    return CheckOutcome(
        result=CR.PASS, field=DF.NET_QUANTITY, expected=expected, detected=value,
        reason=f"Net quantity is declared in the standard unit '{unit}'.",
        confidence=ctx.confidence(DF.NET_QUANTITY),
        evidence=ctx.evidence_for(DF.NET_QUANTITY, "Net quantity declaration"),
    )


# --------------------------------------------------------------------------- #
# LM-PC-007 / 008 - dates
# --------------------------------------------------------------------------- #
def validate_manufacture_date(ctx: EvaluationContext) -> CheckOutcome:
    expected = "Month and year of manufacture or pre-packing."
    field = _first_present(
        ctx, (DF.MANUFACTURE_DATE, DF.PACKING_DATE, DF.IMPORT_DATE)
    )
    if field is None:
        return _missing(
            DF.MANUFACTURE_DATE, expected,
            "No month and year of manufacture, packing or import was detected, as "
            "required by Rule 6(1)(d).",
        )

    raw = ctx.value(field)
    parsed, fmt = P.parse_date_value(raw)
    evidence = ctx.evidence_for(field, "Date declaration")

    if parsed is None:
        return CheckOutcome(
            result=CR.REQUIRES_HUMAN_REVIEW, field=field, expected=expected,
            detected=raw,
            reason=(
                f"A date declaration was detected ('{raw}') but it could not be parsed "
                f"into a valid month and year ({fmt}). Verify the declared date."
            ),
            confidence=0.55, evidence=evidence, details={"format": fmt},
        )

    today = date.today()
    if (parsed - today).days > FUTURE_DATE_TOLERANCE_DAYS:
        return CheckOutcome(
            result=CR.REQUIRES_HUMAN_REVIEW, field=field, expected=expected,
            detected=raw,
            reason=(
                f"The detected manufacture/packing date ({parsed:%B %Y}) is in the "
                "future, which may indicate an OCR misread or a mislabelled package. "
                "Verify against the physical package."
            ),
            confidence=0.60, evidence=evidence,
            details={"parsed": parsed.isoformat(), "format": fmt},
        )

    return CheckOutcome(
        result=CR.PASS, field=field, expected=expected, detected=raw,
        reason=f"Date of manufacture/packing is declared as {parsed:%B %Y} ({fmt}).",
        confidence=ctx.confidence(field), evidence=evidence,
        details={"parsed": parsed.isoformat(), "format": fmt},
    )


def validate_best_before(ctx: EvaluationContext) -> CheckOutcome:
    expected = "'Best before' or 'Use by' date, month and year."
    if not ctx.has(DF.BEST_BEFORE):
        return CheckOutcome(
            result=CR.FAIL, field=DF.BEST_BEFORE, expected=expected, detected="Not found",
            reason=(
                f"The product was classified as {ctx.classification.category.label}, which "
                "may become unfit for human consumption, but no 'best before' or 'use by' "
                "declaration was detected (Rule 6(1)(da))."
            ),
            confidence=0.75,
        )

    raw = ctx.value(DF.BEST_BEFORE)
    parsed, fmt = P.parse_date_value(raw)
    evidence = ctx.evidence_for(DF.BEST_BEFORE, "Best before declaration")

    if parsed is None:
        # "Best before 9 months from packaging" is a legitimate declaration form.
        if re.search(r"\b(?:month|months|year|years|days?)\b", raw, re.IGNORECASE):
            return CheckOutcome(
                result=CR.PASS, field=DF.BEST_BEFORE, expected=expected, detected=raw,
                reason=(
                    f"A relative 'best before' declaration was detected ('{raw}'). "
                    "Confirm it resolves to a determinable date with the packing date."
                ),
                confidence=0.65, evidence=evidence,
            )
        return CheckOutcome(
            result=CR.REQUIRES_HUMAN_REVIEW, field=DF.BEST_BEFORE, expected=expected,
            detected=raw,
            reason=f"A 'best before' declaration was detected ('{raw}') but could not be parsed.",
            confidence=0.50, evidence=evidence,
        )

    if ctx.extraction.dates_interchanged:
        return CheckOutcome(
            result=CR.REQUIRES_HUMAN_REVIEW, field=DF.BEST_BEFORE, expected=expected,
            detected=raw,
            reason=(
                f"The extracted 'best before' and manufacture/packing dates appeared inverted "
                f"and were automatically interchanged (best before set to '{raw}'). "
                "Verify both dates against the physical package."
            ),
            confidence=0.55, evidence=evidence,
            details={"parsed": parsed.isoformat(), "dates_interchanged": True},
        )

    for prod_field in (DF.MANUFACTURE_DATE, DF.PACKING_DATE):
        if not ctx.has(prod_field):
            continue
        prod_parsed, _ = P.parse_date_value(ctx.value(prod_field))
        if prod_parsed is None:
            continue
        if parsed < prod_parsed:
            return CheckOutcome(
                result=CR.REQUIRES_HUMAN_REVIEW, field=DF.BEST_BEFORE, expected=expected,
                detected=raw,
                reason=(
                    f"The detected 'best before' date ({parsed:%d %B %Y}) precedes the "
                    f"{prod_field.label.lower()} ({prod_parsed:%d %B %Y}), suggesting the "
                    "dates were swapped or misread. Verify against the physical package."
                ),
                confidence=0.50, evidence=evidence,
                details={"parsed": parsed.isoformat(), "prod_parsed": prod_parsed.isoformat()},
            )
        if parsed == prod_parsed and parsed < date.today():
            return CheckOutcome(
                result=CR.REQUIRES_HUMAN_REVIEW, field=DF.BEST_BEFORE, expected=expected,
                detected=raw,
                reason=(
                    f"The detected 'best before' date ({parsed:%d %B %Y}) is identical to the "
                    f"{prod_field.label.lower()}; verify against the physical package before "
                    "treating the commodity as expired."
                ),
                confidence=0.50, evidence=evidence,
                details={"parsed": parsed.isoformat(), "prod_parsed": prod_parsed.isoformat()},
            )

    if parsed < date.today():
        return CheckOutcome(
            result=CR.FAIL, field=DF.BEST_BEFORE, expected=expected, detected=raw,
            reason=(
                f"The declared 'best before' date ({parsed:%d %B %Y}) has already passed. "
                "An expired commodity offered for sale warrants immediate field action."
            ),
            confidence=0.80, severity_override=Severity.CRITICAL, evidence=evidence,
            details={"parsed": parsed.isoformat()},
        )

    return CheckOutcome(
        result=CR.PASS, field=DF.BEST_BEFORE, expected=expected, detected=raw,
        reason=f"'Best before' is declared as {parsed:%d %B %Y} ({fmt}).",
        confidence=ctx.confidence(DF.BEST_BEFORE), evidence=evidence,
    )


# --------------------------------------------------------------------------- #
# LM-PC-009 .. 012 - retail sale price
# --------------------------------------------------------------------------- #
def validate_mrp_present(ctx: EvaluationContext) -> CheckOutcome:
    expected = "Retail sale price (maximum retail price) of the package."
    if not ctx.has(DF.RETAIL_SALE_PRICE):
        return _missing(
            DF.RETAIL_SALE_PRICE, expected,
            "No retail sale price declaration was detected. Rule 6(1)(e) requires the "
            "retail sale price to be declared on the package.",
        )

    value = ctx.value(DF.RETAIL_SALE_PRICE)
    amount = P.normalize_number(value)
    evidence = ctx.evidence_for(DF.RETAIL_SALE_PRICE, "MRP declaration")

    if amount is None or amount <= 0:
        return CheckOutcome(
            result=CR.FAIL, field=DF.RETAIL_SALE_PRICE, expected=expected, detected=value,
            reason=f"The retail sale price was read as '{value}', which is not a valid price.",
            confidence=0.78, evidence=evidence,
        )

    outcome = _present(ctx, DF.RETAIL_SALE_PRICE, expected, "MRP declaration")
    outcome.details = {"amount": amount}
    return outcome


def validate_mrp_inclusive_of_taxes(ctx: EvaluationContext) -> CheckOutcome:
    expected = "The price declaration must indicate that it is inclusive of all taxes."
    value = ctx.value(DF.RETAIL_SALE_PRICE)
    evidence = ctx.evidence_for(DF.RETAIL_SALE_PRICE, "MRP declaration")

    if ctx.extraction.mrp_inclusive_of_taxes:
        return CheckOutcome(
            result=CR.PASS, field=DF.RETAIL_SALE_PRICE, expected=expected,
            detected=f"{value} (inclusive-of-taxes wording detected)",
            reason=(
                "The package carries wording indicating the price is inclusive of all "
                "taxes, as required by Rule 6(1)(e)."
            ),
            confidence=0.85, evidence=evidence,
        )

    return CheckOutcome(
        result=CR.FAIL, field=DF.RETAIL_SALE_PRICE, expected=expected, detected=value,
        reason=(
            "The price is declared but no wording indicating that it is inclusive of all "
            "taxes was detected. Rule 6(1)(e) requires the declaration to clearly "
            "indicate that it is the maximum retail price inclusive of all taxes."
        ),
        confidence=0.70, evidence=evidence,
    )


def validate_mrp_currency(ctx: EvaluationContext) -> CheckOutcome:
    expected = "Price expressed in Indian currency (₹ / Rs. / INR)."
    evidence = ctx.evidence_for(DF.RETAIL_SALE_PRICE, "MRP declaration")
    cand = ctx.extraction.get(DF.RETAIL_SALE_PRICE)
    raw = (cand.ref.raw_text if cand and cand.ref else ctx.value(DF.RETAIL_SALE_PRICE)).lower()

    has_indian = any(tok in raw for tok in P.CURRENCY_TOKENS)
    if not has_indian and cand and cand.ref:
        # Also accept when the MRP label box on the same page carries ₹/Rs./INR
        # (common in two-column layouts where "MRP. ₹" sits beside "10.00").
        page = next((p for p in ctx.pages if p.image_key == cand.ref.image_key), None)
        if page is not None:
            has_indian = any(
                re.search(r"\bm\.?\s?r\.?\s?p\.?", b.text, re.IGNORECASE)
                and any(tok in b.text.lower() for tok in P.CURRENCY_TOKENS)
                for b in page.boxes
            )

    if has_indian:
        return CheckOutcome(
            result=CR.PASS, field=DF.RETAIL_SALE_PRICE, expected=expected,
            detected=ctx.value(DF.RETAIL_SALE_PRICE),
            reason="The price is expressed in Indian currency.",
            confidence=0.85, evidence=evidence,
        )

    # A foreign currency symbol is a genuine finding; no symbol at all is ambiguous.
    if re.search(r"[$€£¥]|\b(?:usd|eur|gbp|aed|sgd)\b", raw):
        return CheckOutcome(
            result=CR.FAIL, field=DF.RETAIL_SALE_PRICE, expected=expected,
            detected=ctx.value(DF.RETAIL_SALE_PRICE),
            reason=(
                "A foreign currency indicator was detected alongside the price. "
                "Rule 6(1)(e) requires the retail sale price to be declared in Indian "
                "currency."
            ),
            confidence=0.75, evidence=evidence,
        )

    return CheckOutcome(
        result=CR.REQUIRES_HUMAN_REVIEW, field=DF.RETAIL_SALE_PRICE, expected=expected,
        detected=ctx.value(DF.RETAIL_SALE_PRICE),
        reason=(
            "No explicit currency indicator was detected next to the price. This is "
            "commonly an OCR limitation rather than a labelling defect - verify on the "
            "physical package."
        ),
        confidence=0.45, evidence=evidence,
    )


def validate_mrp_unambiguous(ctx: EvaluationContext) -> CheckOutcome:
    expected = "Exactly one unambiguous maximum retail price on the package."
    candidates = ctx.extraction.price_candidates
    primary = ctx.value(DF.RETAIL_SALE_PRICE)

    if len(candidates) <= 1:
        return CheckOutcome(
            result=CR.PASS, field=DF.RETAIL_SALE_PRICE, expected=expected, detected=primary,
            reason="A single retail sale price was detected on the package.",
            confidence=ctx.confidence(DF.RETAIL_SALE_PRICE),
            evidence=ctx.evidence_for(DF.RETAIL_SALE_PRICE, "MRP declaration"),
        )

    listed = ", ".join(c.value for c in candidates[:5])
    evidence = [
        e for e in (
            EvidenceRef.from_source(c.ref, f"Price value {c.value}")
            for c in candidates[:4]
        ) if e
    ]
    return CheckOutcome(
        result=CR.REQUIRES_HUMAN_REVIEW, field=DF.RETAIL_SALE_PRICE, expected=expected,
        detected=listed,
        reason=(
            f"{len(candidates)} distinct price-like values were detected ({listed}). "
            "These may be a revised price, a promotional price, a per-unit price or a "
            "multi-pack price rather than conflicting MRPs. Verify which value is the "
            "operative maximum retail price before treating this as a violation."
        ),
        confidence=0.55, evidence=evidence,
        details={"candidates": [c.value for c in candidates]},
    )


# --------------------------------------------------------------------------- #
# LM-PC-013 / 014 - consumer care, unit sale price
# --------------------------------------------------------------------------- #
def validate_consumer_care(ctx: EvaluationContext) -> CheckOutcome:
    expected = (
        "Name, address, telephone number and e-mail address of the person or office "
        "to be contacted for consumer complaints."
    )
    if not ctx.has(DF.CONSUMER_CARE):
        return _missing(
            DF.CONSUMER_CARE, expected,
            "No consumer care contact details were detected. Rule 6(2) requires the "
            "name, address, telephone number and e-mail address of the contact for "
            "consumer complaints.",
        )

    value = ctx.value(DF.CONSUMER_CARE)
    has_email = bool(P.RE_EMAIL.search(value))
    has_phone = bool(P.RE_PHONE.search(value))
    evidence = ctx.evidence_for(DF.CONSUMER_CARE, "Consumer care declaration")

    if has_email and has_phone:
        return CheckOutcome(
            result=CR.PASS, field=DF.CONSUMER_CARE, expected=expected, detected=value,
            reason="Both a telephone number and an e-mail address were detected.",
            confidence=ctx.confidence(DF.CONSUMER_CARE), evidence=evidence,
        )

    missing = "e-mail address" if has_phone else "telephone number"
    return CheckOutcome(
        result=CR.FAIL, field=DF.CONSUMER_CARE, expected=expected, detected=value,
        reason=(
            f"Consumer care details were detected but no {missing} was found. "
            "Rule 6(2) requires both a telephone number and an e-mail address."
        ),
        confidence=0.68, severity_override=Severity.MEDIUM, evidence=evidence,
    )


def validate_unit_sale_price(ctx: EvaluationContext) -> CheckOutcome:
    expected = "Unit sale price in rupees, rounded to two decimal places."
    if ctx.has(DF.UNIT_SALE_PRICE):
        return _present(ctx, DF.UNIT_SALE_PRICE, expected, "Unit sale price declaration")
    return CheckOutcome(
        result=CR.FAIL, field=DF.UNIT_SALE_PRICE, expected=expected, detected="Not found",
        reason=(
            "No unit sale price declaration was detected. Rule 6(11) requires the unit "
            "sale price to be declared where it differs from the retail sale price."
        ),
        confidence=0.62,
    )


# --------------------------------------------------------------------------- #
# LM-PC-015 / 016 - font geometry (Rule 7)
# --------------------------------------------------------------------------- #
def validate_font_height(ctx: EvaluationContext) -> CheckOutcome:
    expected = "Character height meeting Rule 7 Table-I for the principal display panel area."

    if not ctx.font_measurements:
        return CheckOutcome(
            result=CR.REQUIRES_HUMAN_REVIEW, expected=expected,
            detected="No measurable declaration text",
            reason=(
                "No declaration text was available to measure. Verify character heights "
                "physically during field verification."
            ),
            confidence=0.30,
        )

    # Attach the declaration whose characters measured smallest as evidence.
    smallest_measurement = min(ctx.font_measurements, key=lambda m: m.char_height_px)
    font_evidence = _evidence_for_measured_text(ctx, smallest_measurement.text)

    if not ctx.is_calibrated:
        heights = [m.char_height_px for m in ctx.font_measurements]
        smallest = min(heights)
        return CheckOutcome(
            result=CR.REQUIRES_HUMAN_REVIEW, expected=expected,
            evidence=font_evidence,
            detected=f"Smallest measured declaration text: {smallest:.1f} pixels",
            reason=(
                f"Estimated character height of the smallest key declaration is "
                f"{smallest:.1f} pixels. Physical size cannot be reliably determined "
                "from this image because no calibration reference was supplied. "
                "Result: potential issue — field verification required."
            ),
            confidence=0.35,
            details={
                "calibrated": False,
                "measurements": [
                    {"text": m.text, "height_px": m.char_height_px}
                    for m in ctx.font_measurements
                ],
            },
        )

    below = [
        m for m in ctx.font_measurements
        if m.verdict is FontVerdict.BELOW_THRESHOLD_ESTIMATE
    ]
    requirement = ctx.rule7_requirement
    req_mm = requirement.min_height_mm if requirement else 0.0

    if below:
        worst = min(below, key=lambda m: m.estimated_height_mm or 0.0)
        return CheckOutcome(
            result=CR.REQUIRES_HUMAN_REVIEW, expected=f"At least {req_mm:.1f} mm",
            evidence=_evidence_for_measured_text(ctx, worst.text),
            detected=f"≈ {worst.estimated_height_mm:.2f} mm ('{worst.text[:40]}')",
            reason=(
                f"{worst.explanation} Because this is an automated estimate derived from "
                "a photograph, confirm the printed height with a calibrated instrument "
                "before initiating action."
            ),
            confidence=0.55,
            details={
                "calibrated": True,
                "required_mm": req_mm,
                "measurements": [
                    {
                        "text": m.text,
                        "height_px": m.char_height_px,
                        "height_mm": m.estimated_height_mm,
                        "verdict": m.verdict.value,
                    }
                    for m in ctx.font_measurements
                ],
            },
        )

    smallest = min(ctx.font_measurements, key=lambda m: m.estimated_height_mm or 0.0)
    return CheckOutcome(
        result=CR.PASS, expected=f"At least {req_mm:.1f} mm",
        detected=f"≈ {smallest.estimated_height_mm:.2f} mm (smallest key declaration)",
        reason=(
            f"All measured key declarations meet the Rule 7 Table-I minimum of "
            f"{req_mm:.1f} mm on the supplied calibration. This is an automated "
            "estimate, not a field-verified measurement."
        ),
        confidence=0.70,
        details={"calibrated": True, "required_mm": req_mm},
    )


def validate_letter_width_ratio(ctx: EvaluationContext) -> CheckOutcome:
    expected = "Character width not less than one third of character height (Rule 7(3))."
    measured = [m for m in ctx.font_measurements if m.width_ratio_ok is not None]

    if not measured:
        return CheckOutcome(
            result=CR.NOT_APPLICABLE, expected=expected,
            detected="No measurable text",
            reason="No declaration text was available for width analysis.",
            confidence=0.0,
        )

    failing = [m for m in measured if m.width_ratio_ok is False]
    if failing:
        worst = min(failing, key=lambda m: m.width_ratio)
        return CheckOutcome(
            result=CR.REQUIRES_HUMAN_REVIEW, expected=expected,
            detected=f"Width/height ratio ≈ {worst.width_ratio:.2f} ('{worst.text[:40]}')",
            reason=(
                f"The mean glyph width-to-height ratio of '{worst.text[:40]}' is "
                f"approximately {worst.width_ratio:.2f}, below the one-third minimum in "
                "Rule 7(3). This estimate is derived from OCR bounding boxes and is "
                "sensitive to letter spacing, so verify the printed characters directly."
            ),
            confidence=0.45,
        )

    return CheckOutcome(
        result=CR.PASS, expected=expected,
        detected=f"Minimum observed ratio ≈ {min(m.width_ratio for m in measured):.2f}",
        reason="Character width-to-height ratios are consistent with Rule 7(3).",
        confidence=0.60,
    )


# --------------------------------------------------------------------------- #
# LM-PC-017 .. 020 - readability, contrast, language, placement
# --------------------------------------------------------------------------- #
def validate_legibility(ctx: EvaluationContext) -> CheckOutcome:
    expected = "All declarations legible and prominent (Rule 9(1)(a))."
    report = ctx.readability
    detected = f"Readability indicator {report.score:.0f}/100 ({report.band})"

    if report.score <= 0:
        return CheckOutcome(
            result=CR.REQUIRES_HUMAN_REVIEW, expected=expected, detected=detected,
            reason=(
                "No text could be recognised on the supplied images, so legibility "
                "cannot be assessed automatically. Re-capture the label or verify in "
                "the field."
            ),
            confidence=0.30, details=report.components,
        )

    if report.needs_field_verification:
        return CheckOutcome(
            result=CR.REQUIRES_HUMAN_REVIEW, expected=expected, detected=detected,
            reason=(
                f"The machine-generated readability indicator is {report.score:.0f}/100 "
                f"({report.band}). " + " ".join(report.findings[:3]) +
                " This indicator is not itself a statutory measurement of legibility; "
                "confirm against the physical package."
            ),
            confidence=0.50, details=report.components,
        )

    return CheckOutcome(
        result=CR.PASS, expected=expected, detected=detected,
        reason=(
            f"The machine-generated readability indicator is {report.score:.0f}/100 "
            f"({report.band}), consistent with legible declarations."
        ),
        confidence=0.65, details=report.components,
    )


def validate_contrast(ctx: EvaluationContext) -> CheckOutcome:
    expected = "Price and quantity numerals in a conspicuously contrasting colour."
    if not ctx.contrast_by_field:
        return CheckOutcome(
            result=CR.REQUIRES_HUMAN_REVIEW, expected=expected, detected="Not measured",
            reason=(
                "Contrast of the price/quantity declarations could not be measured. "
                "Verify on the physical package."
            ),
            confidence=0.30,
        )

    low = {k: v for k, v in ctx.contrast_by_field.items() if v < LOW_CONTRAST}
    if low:
        worst_field, worst_value = min(low.items(), key=lambda kv: kv[1])
        # Point the evidence crop at the declaration that measured poorly.
        worst_df = next(
            (f for f in (DF.RETAIL_SALE_PRICE, DF.NET_QUANTITY) if f.label == worst_field),
            None,
        )
        return CheckOutcome(
            result=CR.REQUIRES_HUMAN_REVIEW, expected=expected,
            field=worst_df,
            evidence=(
                ctx.evidence_for(worst_df, f"Low measured contrast ({worst_value:.0f}/100)")
                if worst_df else []
            ),
            detected=f"{worst_field}: contrast index {worst_value:.0f}/100",
            reason=(
                f"The measured contrast of the {worst_field} declaration is "
                f"{worst_value:.0f}/100, which is low. Photographic lighting, glare and "
                "reflective packaging materially affect this measurement, so confirm "
                "the printed contrast physically before treating it as a Rule 9(1)(b) "
                "violation. Note that declarations blown, formed or moulded on glass or "
                "plastic are exempt from the contrasting-colour requirement."
            ),
            confidence=0.45, details=ctx.contrast_by_field,
        )

    best = min(ctx.contrast_by_field.values())
    return CheckOutcome(
        result=CR.PASS, expected=expected,
        detected=f"Minimum measured contrast index {best:.0f}/100",
        reason="Price and quantity declarations contrast adequately with their background.",
        confidence=0.60, details=ctx.contrast_by_field,
    )


def validate_language(ctx: EvaluationContext) -> CheckOutcome:
    expected = "Declarations in Hindi (Devanagari) or English."
    scripts = ctx.extraction.scripts

    if not scripts:
        return CheckOutcome(
            result=CR.REQUIRES_HUMAN_REVIEW, expected=expected, detected="No script detected",
            reason="No recognisable text was detected, so the language cannot be assessed.",
            confidence=0.30,
        )

    if scripts & {"Latin", "Devanagari"}:
        return CheckOutcome(
            result=CR.PASS, expected=expected, detected=", ".join(sorted(scripts)),
            reason=(
                f"Declarations appear in {', '.join(sorted(scripts))} script, satisfying "
                "Rule 9(4)."
            ),
            confidence=0.70,
        )

    return CheckOutcome(
        result=CR.REQUIRES_HUMAN_REVIEW, expected=expected, detected=", ".join(sorted(scripts)),
        reason=(
            "Mandatory declarations in Hindi or English could not be confirmed. Note "
            "that the OCR model used here recognises Latin and Devanagari text; other "
            "Indian scripts may not be detected. Verify manually."
        ),
        confidence=0.40,
    )


def validate_pdp_placement(ctx: EvaluationContext) -> CheckOutcome:
    expected = "Declarations on the principal display panel, with clear space around the quantity."
    front_pages = [p for p in ctx.pages if p.category in ("FRONT", "MRP_CLOSEUP")]

    if not front_pages:
        return CheckOutcome(
            result=CR.REQUIRES_HUMAN_REVIEW, expected=expected,
            detected="No front-panel image supplied",
            reason=(
                "No image of the front panel was supplied, so placement of the "
                "declarations on the principal display panel cannot be assessed. "
                "Upload a front-panel photograph or verify in the field."
            ),
            confidence=0.30,
        )

    cand = ctx.extraction.get(DF.NET_QUANTITY)
    if cand is None or cand.ref is None:
        return CheckOutcome(
            result=CR.REQUIRES_HUMAN_REVIEW, expected=expected,
            detected="Quantity declaration not localised",
            reason=(
                "The net quantity declaration could not be localised to a specific image "
                "region, so its placement cannot be assessed automatically."
            ),
            confidence=0.30,
        )

    on_front = cand.ref.image_key in {p.image_key for p in front_pages}
    if on_front:
        return CheckOutcome(
            result=CR.PASS, expected=expected,
            detected=f"Quantity declaration found on '{cand.ref.image_key}'",
            reason=(
                "The net quantity declaration was located on an image designated as the "
                "front / principal display panel. The prescribed clear space around the "
                "declaration should still be confirmed physically."
            ),
            confidence=0.55,
            evidence=ctx.evidence_for(DF.NET_QUANTITY, "Quantity declaration placement"),
        )

    return CheckOutcome(
        result=CR.REQUIRES_HUMAN_REVIEW, expected=expected,
        detected=f"Quantity declaration found on '{cand.ref.image_key}'",
        reason=(
            "The net quantity declaration was detected on an image not designated as the "
            "front panel. Rule 8(1) requires declarations to appear on the principal "
            "display panel. Confirm which face constitutes the principal display panel "
            "on the physical package."
        ),
        confidence=0.45,
        evidence=ctx.evidence_for(DF.NET_QUANTITY, "Quantity declaration placement"),
    )


# --------------------------------------------------------------------------- #
# LM-PC-021 / 022 - e-commerce
# --------------------------------------------------------------------------- #
def validate_ecommerce_declarations(ctx: EvaluationContext) -> CheckOutcome:
    expected = (
        "All mandatory declarations under Rule 6(1) displayed on the listing, except "
        "the month and year of manufacture."
    )
    comparison = ctx.comparison
    if comparison is None:
        return CheckOutcome(
            result=CR.NOT_APPLICABLE, expected=expected, detected="",
            reason="No e-commerce listing was supplied.", confidence=0.0,
        )

    missing = comparison.missing_on_listing
    if not missing:
        return CheckOutcome(
            result=CR.PASS, expected=expected, detected="All checked declarations present",
            reason=(
                "All mandatory declarations checked against the listing were present, as "
                "required by Rule 6(10)."
            ),
            confidence=0.70,
        )

    names = ", ".join(f.label for f in missing)
    return CheckOutcome(
        result=CR.FAIL, expected=expected, detected=f"Missing: {names}",
        reason=(
            f"The following mandatory declarations were not found on the e-commerce "
            f"listing: {names}. Rule 6(10) requires an e-commerce entity to display the "
            "declarations specified in Rule 6(1), except the month and year of manufacture."
        ),
        confidence=0.72,
        details={"missing": [f.value for f in missing]},
    )


def validate_cross_source_consistency(ctx: EvaluationContext) -> CheckOutcome:
    expected = "Listing declarations consistent with the package; price not above the declared MRP."
    comparison = ctx.comparison
    if comparison is None:
        return CheckOutcome(
            result=CR.NOT_APPLICABLE, expected=expected, detected="",
            reason="No e-commerce listing was supplied.", confidence=0.0,
        )

    if comparison.price_exceeds_mrp:
        return CheckOutcome(
            result=CR.FAIL, field=DF.RETAIL_SALE_PRICE, expected=expected,
            detected=" ".join(comparison.notes),
            reason=(
                " ".join(comparison.notes) +
                " Rule 18(1) prohibits sale of a packaged commodity at a price exceeding "
                "the retail sale price declared on the package."
            ),
            confidence=0.80, severity_override=Severity.CRITICAL,
            details={
                "package_mrp": comparison.package_mrp,
                "listing_mrp": comparison.listing_mrp,
                "listing_selling_price": comparison.listing_selling_price,
            },
        )

    mismatches = comparison.mismatches
    if mismatches:
        detail = "; ".join(f"{c.field.label}: {c.detail}" for c in mismatches)
        return CheckOutcome(
            result=CR.FAIL, expected=expected,
            detected=f"{len(mismatches)} field(s) differ",
            reason=(
                f"The listing and the package disagree on {len(mismatches)} declaration(s). "
                f"{detail}"
            ),
            confidence=0.72,
            details={"mismatches": [c.field.value for c in mismatches]},
        )

    reviews = comparison.reviews
    if reviews:
        detail = "; ".join(f"{c.field.label}: {c.detail}" for c in reviews)
        return CheckOutcome(
            result=CR.REQUIRES_HUMAN_REVIEW, expected=expected,
            detected=f"{len(reviews)} field(s) similar but not identical",
            reason=(
                f"{len(reviews)} declaration(s) are similar but not identical between the "
                f"package and the listing. {detail} These are commonly formatting "
                "differences rather than violations - confirm before acting."
            ),
            confidence=0.50,
        )

    return CheckOutcome(
        result=CR.PASS, expected=expected, detected="All compared fields agree",
        reason="The listing declarations are consistent with those on the package.",
        confidence=0.75,
    )


#: Name -> validator, referenced by ``validator`` in the rule JSON.
VALIDATORS = {
    "validate_manufacturer_present": validate_manufacturer_present,
    "validate_importer_present": validate_importer_present,
    "validate_country_of_origin": validate_country_of_origin,
    "validate_generic_name": validate_generic_name,
    "validate_net_quantity_present": validate_net_quantity_present,
    "validate_net_quantity_units": validate_net_quantity_units,
    "validate_manufacture_date": validate_manufacture_date,
    "validate_best_before": validate_best_before,
    "validate_mrp_present": validate_mrp_present,
    "validate_mrp_inclusive_of_taxes": validate_mrp_inclusive_of_taxes,
    "validate_mrp_currency": validate_mrp_currency,
    "validate_mrp_unambiguous": validate_mrp_unambiguous,
    "validate_consumer_care": validate_consumer_care,
    "validate_unit_sale_price": validate_unit_sale_price,
    "validate_font_height": validate_font_height,
    "validate_letter_width_ratio": validate_letter_width_ratio,
    "validate_legibility": validate_legibility,
    "validate_contrast": validate_contrast,
    "validate_language": validate_language,
    "validate_pdp_placement": validate_pdp_placement,
    "validate_ecommerce_declarations": validate_ecommerce_declarations,
    "validate_cross_source_consistency": validate_cross_source_consistency,
}
