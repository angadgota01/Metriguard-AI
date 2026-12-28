"""Structured declaration extraction from OCR output.

Every extracted value keeps a pointer back to the exact OCR box (and therefore
the exact pixels) it came from. That provenance is what makes the evidence
chain in the UI real rather than decorative.

Matching runs in two passes per field:

1. **Inline** - the label and its value share one OCR box
   (``"MRP Rs. 249.00"``).
2. **Adjacent** - the label sits in one box and the value in the next box(es)
   in reading order (``"Net Quantity:"`` / ``"500 g"``), which is common on
   multi-column packaging.
"""

from __future__ import annotations

from datetime import date, timedelta
import re
from dataclasses import dataclass, field as dc_field

from ..core.enums import DeclarationField as DF
from ..core.enums import ExtractionSource
from ..perception.ocr_engine import OcrBox
from . import patterns as P

#: How many following boxes to glue on when hunting for an adjacent value.
ADJACENT_LOOKAHEAD = 2


@dataclass
class SourceRef:
    """Pointer from a value back to the pixels that produced it."""

    image_key: str
    ocr_index: int
    bbox: tuple[int, int, int, int]
    raw_text: str
    ocr_confidence: float = 0.0


@dataclass
class FieldCandidate:
    value: str
    normalized_value: str = ""
    confidence: float = 0.0
    source: ExtractionSource = ExtractionSource.REGEX
    ref: SourceRef | None = None
    note: str = ""
    is_adjacent: bool = False


@dataclass
class PageOcr:
    """OCR output for a single uploaded image."""

    image_key: str
    category: str
    boxes: list[OcrBox]
    image_id: int | None = None

    @property
    def text(self) -> str:
        return "\n".join(b.text for b in self.boxes)


@dataclass
class ExtractionResult:
    fields: dict[DF, FieldCandidate] = dc_field(default_factory=dict)
    #: Every price-like value seen, for the ambiguous-MRP check (LM-PC-012).
    price_candidates: list[FieldCandidate] = dc_field(default_factory=list)
    #: Quantities using non-standard units (LM-PC-006).
    nonstandard_quantities: list[FieldCandidate] = dc_field(default_factory=list)
    scripts: set[str] = dc_field(default_factory=set)
    mrp_inclusive_of_taxes: bool = False
    dates_interchanged: bool = False
    notes: list[str] = dc_field(default_factory=list)

    def get(self, f: DF) -> FieldCandidate | None:
        return self.fields.get(f)

    def value_of(self, f: DF) -> str:
        cand = self.fields.get(f)
        return cand.value if cand else ""

    def has(self, f: DF) -> bool:
        cand = self.fields.get(f)
        return bool(cand and cand.value.strip())


# --------------------------------------------------------------------------- #
# Context building
# --------------------------------------------------------------------------- #
@dataclass
class _Context:
    """A text window plus the box that should be credited as its source."""

    text: str
    primary: OcrBox
    page: PageOcr
    is_adjacent: bool = False
    pair_quality: float = 1.0

    def ref(self) -> SourceRef:
        return SourceRef(
            image_key=self.page.image_key,
            ocr_index=self.primary.line_index,
            bbox=self.primary.bbox,
            raw_text=self.primary.text,
            ocr_confidence=self.primary.confidence,
        )


def _boxes_near(a: OcrBox, b: OcrBox) -> bool:
    """True when two OCR boxes are spatially close enough to form one label+value pair."""
    ax1, ay1, ax2, ay2 = a.bbox
    bx1, by1, bx2, by2 = b.bbox
    aw, ah = max(1, ax2 - ax1), max(1, ay2 - ay1)
    bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
    # Line thickness is the shorter dimension for multi-char labels (works for both
    # horizontal and 90-degree rotated labels).
    scale = max(min(aw, ah), min(bw, bh), 16.0)
    x_gap = max(0, max(ax1, bx1) - min(ax2, bx2))
    y_gap = max(0, max(ay1, by1) - min(ay2, by2))
    x_overlap = min(ax2, bx2) - max(ax1, bx1)
    y_overlap = min(ay2, by2) - max(ay1, by1)
    vertical_a = ah > 1.5 * aw and len(a.text.strip()) >= 3
    vertical_b = bh > 1.5 * bw and len(b.text.strip()) >= 3
    if vertical_a and vertical_b:
        return (x_overlap > 0 or x_gap <= 1.5 * scale) and y_gap <= 5.0 * scale
    same_row = (y_overlap > 0 or y_gap <= 0.8 * scale) and x_gap <= 4.0 * scale
    same_col = (x_overlap > 0 or x_gap <= 2.0 * scale) and y_gap <= 4.5 * scale
    return same_row or same_col


def _pair_score(a: OcrBox, b: OcrBox) -> float:
    """Alignment quality (0.85..1.0) between two adjacent boxes."""
    ax1, ay1, ax2, ay2 = a.bbox
    bx1, by1, bx2, by2 = b.bbox
    aw, ah = max(1, ax2 - ax1), max(1, ay2 - ay1)
    bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
    scale = max(min(aw, ah), min(bw, bh), 16.0)
    ax_mid, ay_mid = (ax1 + ax2) / 2.0, (ay1 + ay2) / 2.0
    bx_mid, by_mid = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
    x_overlap = min(ax2, bx2) - max(ax1, bx1)
    y_overlap = min(ay2, by2) - max(ay1, by1)
    if x_overlap > 0:
        offset = abs(ax_mid - bx_mid) + max(0, max(ay1, by1) - min(ay2, by2)) * 0.5
    elif y_overlap > 0:
        offset = abs(ay_mid - by_mid) + max(0, max(ax1, bx1) - min(ax2, bx2)) * 0.5
    else:
        offset = abs(ax_mid - bx_mid) + abs(ay_mid - by_mid)
    return max(0.85, 1.0 - min(0.15, offset / (25.0 * scale)))


def _contexts(pages: list[PageOcr]) -> list[_Context]:
    """Yield inline contexts first, then spatially adjacent label+value contexts."""
    out: list[_Context] = []
    for page in pages:
        for box in page.boxes:
            out.append(_Context(P.normalize_text(box.text), box, page))
    seen_pairs: set[tuple[str, tuple[int, ...]]] = set()
    for page in pages:
        boxes = page.boxes
        # Pair each label box with its best-aligned nearby neighbours both in the
        # same column (below) and in the next column (to the right), so stacked
        # labels don't crowd out right-hand value columns.
        for a in boxes:
            ax1, ay1, ax2, ay2 = a.bbox
            ax_mid = (ax1 + ax2) / 2.0
            ay_mid = (ay1 + ay2) / 2.0
            col_cands = []
            row_cands = []
            for b in boxes:
                if b is a or not _boxes_near(a, b):
                    continue
                bx1, by1, bx2, by2 = b.bbox
                if by1 < ay1 - 4 and bx1 < ax1 - 4:
                    continue
                bx_mid = (bx1 + bx2) / 2.0
                by_mid = (by1 + by2) / 2.0
                if bx1 >= ax2 - 4:
                    r_dist = (bx1 - ax2) + abs(ay_mid - by_mid) * 1.2
                    row_cands.append((r_dist, b))
                if by1 >= ay1 + 0.35 * (ay2 - ay1) and by_mid > ay_mid and abs(ax_mid - bx_mid) <= max(ax2 - ax1, bx2 - bx1, 80):
                    c_dist = max(0.0, by1 - ay2) + abs(ax_mid - bx_mid) * 0.6
                    col_cands.append((c_dist, b))
            selected = (
                [b for _, b in sorted(row_cands, key=lambda kv: kv[0])[:3]]
                + [b for _, b in sorted(col_cands, key=lambda kv: kv[0])[:3]]
            )
            for b in selected:
                key = (page.image_key, (a.line_index, b.line_index))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                out.append(
                    _Context(
                        P.normalize_text(f"{a.text} {b.text}"),
                        b,
                        page,
                        is_adjacent=True,
                        pair_quality=_pair_score(a, b),
                    )
                )
        for i, box in enumerate(boxes):
            for span in range(1, ADJACENT_LOOKAHEAD + 1):
                if i + span >= len(boxes):
                    break
                window = boxes[i : i + span + 1]
                if not all(_boxes_near(window[k], window[k + 1]) for k in range(len(window) - 1)):
                    continue
                key = (page.image_key, tuple(b.line_index for b in window))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                joined = " ".join(b.text for b in window)
                out.append(
                    _Context(
                        P.normalize_text(joined),
                        window[-1],
                        page,
                        is_adjacent=True,
                        pair_quality=_pair_score(window[0], window[-1]) * (0.98 ** (span - 1)),
                    )
                )
    return out


def _confidence(ctx: _Context, base: float) -> float:
    """Blend pattern strength with OCR confidence, penalising adjacency."""
    ocr_conf = max(0.0, min(1.0, ctx.primary.confidence))
    score = base * (0.55 + 0.45 * ocr_conf)
    if ctx.is_adjacent:
        score *= 0.88 * ctx.pair_quality
    return round(min(0.99, score), 4)


def _best(cands: list[FieldCandidate]) -> FieldCandidate | None:
    return max(cands, key=lambda c: c.confidence) if cands else None


# --------------------------------------------------------------------------- #
# Field extractors
# --------------------------------------------------------------------------- #
def _extract_mrp(ctxs: list[_Context], result: ExtractionResult) -> None:
    labelled: list[FieldCandidate] = []
    bare: list[FieldCandidate] = []

    for ctx in ctxs:
        if P.RE_INCLUSIVE_TAXES.search(ctx.text):
            result.mrp_inclusive_of_taxes = True

        # Strip any unit sale price (Rule 6(11)) so it is never mistaken for a
        # competing MRP, while still allowing combined "MRP Rs. 144.00 Rs. 0.31 per g" lines.
        mrp_text = P.RE_UNIT_SALE_PRICE.sub(" ", ctx.text)
        if not mrp_text.strip():
            continue

        if _RE_NUTRITION_CONTEXT.search(mrp_text) and not P.RE_PRICE_CURRENCY.search(mrp_text):
            continue

        if _is_date_value_box(ctx.primary) is not None:
            continue

        for m in P.RE_MRP_LABELLED.finditer(mrp_text):
            trailing = mrp_text[m.end() :]
            if re.match(r"^\s*(?:g|gm|gms|mg|kg|ml|l|kcal|%)\b", trailing, re.IGNORECASE):
                continue
            raw_amt = m["amount"]
            if ("/" in raw_amt or "-" in raw_amt) and P.parse_date_value(raw_amt)[0] is not None:
                continue
            # Reject 6+ digit bare integers (barcodes/dates) without decimals.
            if "." not in raw_amt and len(re.sub(r"\D", "", raw_amt)) >= 6:
                continue
            amount = P.normalize_number(raw_amt)
            if amount is None or amount <= 0 or amount > 500000:
                continue
            labelled.append(
                FieldCandidate(
                    value=f"₹{amount:,.2f}",
                    normalized_value=f"{amount:.2f}",
                    confidence=_confidence(ctx, 0.95),
                    ref=ctx.ref(),
                    note="Matched an explicit MRP / retail sale price label.",
                    is_adjacent=ctx.is_adjacent,
                )
            )

        if not P.RE_MRP_LABELLED.search(mrp_text):
            for m in P.RE_PRICE_CURRENCY.finditer(mrp_text):
                if P.RE_PER_UNIT_SUFFIX.match(mrp_text[m.end() :]):
                    continue
                raw_amt = m["amount"]
                if P.parse_date_value(raw_amt)[0] is not None:
                    continue
                if "." not in raw_amt and len(re.sub(r"\D", "", raw_amt)) >= 6:
                    continue
                amount = P.normalize_number(raw_amt)
                if amount is None or amount <= 0 or amount > 500000:
                    continue
                bare.append(
                    FieldCandidate(
                        value=f"₹{amount:,.2f}",
                        normalized_value=f"{amount:.2f}",
                        confidence=_confidence(ctx, 0.62),
                        ref=ctx.ref(),
                        note="Currency amount without an explicit MRP label.",
                        is_adjacent=ctx.is_adjacent,
                    )
                )

    # Deduplicate by amount, keeping the highest-confidence sighting of each.
    seen: dict[str, FieldCandidate] = {}
    for cand in sorted(labelled + bare, key=lambda c: -c.confidence):
        seen.setdefault(cand.normalized_value, cand)
    result.price_candidates = sorted(seen.values(), key=lambda c: -c.confidence)

    best = _best(labelled) or _best(bare)
    if best:
        result.fields[DF.RETAIL_SALE_PRICE] = best


_RE_NUTRITION_CONTEXT = re.compile(
    r"protein|carbohydrate|\bfat\b|fats|sugar|sodium|fibre|fiber|energy|kcal|"
    r"cholesterol|calcium|iron|vitamin|serving|per\s*100|nutrition|nutritional|"
    r"\brda\b|%\s*dv",
    re.IGNORECASE,
)


def _extract_net_quantity(ctxs: list[_Context], result: ExtractionResult) -> None:
    labelled: list[FieldCandidate] = []
    bare: list[FieldCandidate] = []

    for ctx in ctxs:
        for m in P.RE_NET_QUANTITY_LABELLED.finditer(ctx.text):
            amount = P.normalize_number(m["amount"])
            unit = P.canonical_unit(m["unit"])
            if amount is None or not unit:
                continue
            labelled.append(
                FieldCandidate(
                    value=f"{_fmt_qty(amount)} {unit}",
                    normalized_value=f"{amount}|{unit}",
                    confidence=_confidence(ctx, 0.95),
                    ref=ctx.ref(),
                    note="Matched an explicit net quantity label.",
                    is_adjacent=ctx.is_adjacent,
                )
            )

        if not _ADDRESS_HINT.search(ctx.text) and not re.search(
            r"\b(?:marketed|manufactured|packed|imported)\s*by\b", ctx.text, re.IGNORECASE
        ):
            for m in P.RE_QUANTITY_NONSTANDARD.finditer(ctx.text):
                trailing = ctx.text[m.end() :]
                if re.match(r"^\s*(?:road|rd\.?|street|st\.?|lane|avenue|ave\.?|wide|high|long)\b", trailing, re.IGNORECASE):
                    continue
                amount = P.normalize_number(m["amount"])
                if amount is None:
                    continue
                result.nonstandard_quantities.append(
                    FieldCandidate(
                        value=f"{_fmt_qty(amount)} {m['unit']}",
                        normalized_value=f"{amount}|{m['unit'].lower()}",
                        confidence=_confidence(ctx, 0.80),
                        ref=ctx.ref(),
                        note=f"'{m['unit']}' is not a standard unit under Rule 6(1)(c).",
                    )
                )

        if not P.RE_NET_QUANTITY_LABELLED.search(ctx.text) and not ctx.is_adjacent:
            # A bare "500 g" is a plausible net quantity, but much weaker
            # evidence - and must not swallow a price like "Rs 249".
            if P.RE_PRICE_CURRENCY.search(ctx.text) or P.RE_MRP_LABELLED.search(ctx.text):
                continue
            # Nutrient amounts ("Protein 6 g", "per 100 g") are quantities but
            # never the net quantity of the package.
            if _RE_NUTRITION_CONTEXT.search(ctx.text):
                continue
            for m in P.RE_QUANTITY_BARE.finditer(ctx.text):
                amount = P.normalize_number(m["amount"])
                unit = P.canonical_unit(m["unit"])
                if amount is None or not unit or unit == "n":
                    continue
                bare.append(
                    FieldCandidate(
                        value=f"{_fmt_qty(amount)} {unit}",
                        normalized_value=f"{amount}|{unit}",
                        confidence=_confidence(ctx, 0.55),
                        ref=ctx.ref(),
                        note="Quantity detected without an explicit 'Net Quantity' label.",
                    )
                )

    best = _best(labelled) or _best(bare)
    if best:
        result.fields[DF.NET_QUANTITY] = best


def _fmt_qty(amount: float) -> str:
    return f"{amount:g}"


def _extract_unit_sale_price(ctxs: list[_Context], result: ExtractionResult) -> None:
    cands = []
    for ctx in ctxs:
        for m in P.RE_UNIT_SALE_PRICE.finditer(ctx.text):
            raw_amt = m.group("amount") or m.group("amount2")
            raw_unit = m.group("unit") or m.group("unit2")
            amount = P.normalize_number(raw_amt)
            unit = P.canonical_unit(raw_unit)
            if amount is None or not unit:
                continue
            cands.append(
                FieldCandidate(
                    value=f"₹{amount:,.2f} per {unit}",
                    normalized_value=f"{amount:.2f}|{unit}",
                    confidence=_confidence(ctx, 0.90),
                    ref=ctx.ref(),
                )
            )
    if best := _best(cands):
        result.fields[DF.UNIT_SALE_PRICE] = best


def _clean_entity(raw: str) -> str:
    """Trim a captured organisation/person name to something presentable."""
    text = P.normalize_text(raw)
    # Cut at the next label keyword if the regex over-captured.
    text = re.split(
        r"\b(?:net\s*(?:qty|quantity|wt)|m\.?r\.?p|maximum\s+retail|best\s*before|"
        r"consumer\s*care|customer\s*care|country\s*of\s*origin|batch|mfg|use\s*by)\b",
        text, maxsplit=1, flags=re.IGNORECASE,
    )[0]
    return text.strip(" :;,-–—.").strip()


def _is_plausible_entity(name: str) -> bool:
    """Reject captures that are really dates, prices or bare numbers.

    Without this, "Mfg Date: 03/2026" satisfies a manufacturer pattern and the
    wrong anchor then drags the address heuristic onto the wrong line too.
    """
    if len(name) < 3:
        return False
    if P.RE_LOOKS_LIKE_DATE.match(name):
        return False
    if P.RE_PRICE_CURRENCY.search(name):
        return False
    if re.search(r"\b(?:scan\s+the\s+barcode|smart\s+consumer|for\s+details|regulatory|address\s+or\s+tel|tel\.?\s*no)\b", name, re.IGNORECASE):
        return False
    # An organisation name must contain some letters, not just digits/symbols.
    letters = sum(ch.isalpha() for ch in name)
    return letters >= 3 and letters / len(name) >= 0.4


def _extract_entities(ctxs: list[_Context], result: ExtractionResult) -> None:
    specs = [
        (P.RE_IMPORTER, DF.IMPORTER_NAME, 0.92),
        (P.RE_PACKER, DF.PACKER_NAME, 0.85),
        (P.RE_MANUFACTURER, DF.MANUFACTURER_NAME, 0.90),
    ]
    for regex, field, base in specs:
        cands = []
        for ctx in ctxs:
            m = regex.search(ctx.text)
            if not m:
                continue
            name = _clean_entity(m["name"])
            if not _is_plausible_entity(name):
                continue
            cands.append(
                FieldCandidate(
                    value=name,
                    normalized_value=name.lower(),
                    confidence=_confidence(ctx, base),
                    ref=ctx.ref(),
                )
            )
        if best := _best(cands):
            result.fields[field] = best

    # Fallback when "Mfd./Mktd." before "by: <Company Pvt Ltd>" was clipped at a fold.
    if not result.has(DF.MANUFACTURER_NAME):
        by_re = re.compile(
            r"^\s*by\s*[:\-]\s*(?P<name>.+?\b(?:private\s+limited|pvt\.?\s*ltd\.?|limited|ltd\.?|llp)\b)",
            re.IGNORECASE,
        )
        cands = []
        for ctx in ctxs:
            if ctx.is_adjacent:
                continue
            m = by_re.search(ctx.text)
            if not m:
                continue
            name = _clean_entity(m["name"])
            if _is_plausible_entity(name):
                cands.append(
                    FieldCandidate(
                        value=name,
                        normalized_value=name.lower(),
                        confidence=_confidence(ctx, 0.80),
                        ref=ctx.ref(),
                    )
                )
        if best := _best(cands):
            result.fields[DF.MANUFACTURER_NAME] = best

    # Fallback when "Marketed/Manufactured by:" was cut off above the Consumer Care
    # office block (e.g. "CONSUMER CARE OFFICE, ITC LIMITED,").
    if not result.has(DF.MANUFACTURER_NAME):
        care_co_re = re.compile(
            r"(?:consumer\s*care\s*(?:office|cell)?|customer\s*care|contact)\s*[,:\-]?\s*"
            r"(?P<name>[A-Z][A-Za-z0-9 &.\-]{2,60}?\b(?:PRIVATE\s+LIMITED|PVT\.?\s*LTD\.?|LIMITED|LTD\.?|LLP)\b)",
            re.IGNORECASE,
        )
        cands = []
        for ctx in ctxs:
            if ctx.is_adjacent:
                continue
            m = care_co_re.search(ctx.text)
            if not m:
                continue
            name = _clean_entity(m["name"])
            if _is_plausible_entity(name):
                cands.append(
                    FieldCandidate(
                        value=name,
                        normalized_value=name.lower(),
                        confidence=_confidence(ctx, 0.78),
                        ref=ctx.ref(),
                        note="Company identity extracted from Consumer Care office declaration.",
                    )
                )
        if best := _best(cands):
            result.fields[DF.MANUFACTURER_NAME] = best

    # Address: the line following the entity name is the conventional layout.
    _extract_addresses(ctxs, result)


_RE_PIN_CODE = re.compile(r"\b\d{3}\s?\d{3}\b")

_ADDRESS_HINT = re.compile(
    r"\b(?:plot|road|rd\.?|street|st\.?|lane|nagar|colony|sector|phase|block|"
    r"industrial|estate|midc|district|dist\.?|taluk|village|po\b|p\.o\.|"
    r"pin\b|pin\s*code|india|floor|building|tower|parel|mumbai|delhi|"
    r"bengaluru|bangalore|chennai|kolkata|hyderabad|pune|no\.?\s*\d)\b|" + _RE_PIN_CODE.pattern,
    re.IGNORECASE,
)

_ENTITY_ADDRESS_PAIRS = [
    (DF.MANUFACTURER_NAME, DF.MANUFACTURER_ADDRESS),
    (DF.PACKER_NAME, DF.PACKER_ADDRESS),
    (DF.IMPORTER_NAME, DF.IMPORTER_ADDRESS),
]


def extract_missing_addresses(pages: list[PageOcr], result: ExtractionResult) -> None:
    """Attach an address for any entity still missing one (including Vision-filled entities)."""
    package_pages = [p for p in pages if p.category != "ECOMMERCE_LISTING"]
    target = package_pages or pages
    if not target:
        return
    ctxs = [
        _Context(P.normalize_text(b.text), b, p)
        for p in target
        for b in p.boxes
    ]
    address_ctxs = [
        ctx for ctx in ctxs
        if _ADDRESS_HINT.search(ctx.text) and len(ctx.text) > 10 and sum(c.isalpha() for c in ctx.text) >= 6
    ]
    if not address_ctxs:
        return
    for name_field, addr_field in _ENTITY_ADDRESS_PAIRS:
        if result.has(addr_field):
            continue
        anchor = result.fields.get(name_field)
        if not anchor:
            continue
        same_page = (
            [ctx for ctx in address_ctxs if anchor.ref and ctx.page.image_key == anchor.ref.image_key]
            if anchor.ref else []
        )
        pool = same_page or address_ctxs
        if same_page and anchor.ref:
            below = [ctx for ctx in same_page if ctx.primary.line_index > anchor.ref.ocr_index]
            chosen = min(
                below or same_page,
                key=lambda c: (0 if _RE_PIN_CODE.search(c.text) else 1, abs(c.primary.line_index - anchor.ref.ocr_index)),
            )
        else:
            chosen = min(pool, key=lambda c: 0 if _RE_PIN_CODE.search(c.text) else 1)
        result.fields[addr_field] = FieldCandidate(
            value=P.normalize_text(chosen.text),
            normalized_value=P.normalize_text(chosen.text).lower(),
            confidence=_confidence(chosen, 0.72),
            source=ExtractionSource.HEURISTIC,
            ref=chosen.ref(),
            note="Address inferred from address-like text on the package.",
        )


def _extract_addresses(ctxs: list[_Context], result: ExtractionResult) -> None:
    """Attach an address to each detected entity from nearby address-like text."""
    address_ctxs = [
        ctx for ctx in ctxs
        if not ctx.is_adjacent and _ADDRESS_HINT.search(ctx.text) and len(ctx.text) > 10
        and sum(c.isalpha() for c in ctx.text) >= 6
        and not re.match(r"^\s*(?:by\s*:|mfd\.?\s*by|mktd\.?\s*by|pkd\.?\s*by)", ctx.text, re.IGNORECASE)
    ]
    if not address_ctxs:
        return

    for name_field, addr_field in _ENTITY_ADDRESS_PAIRS:
        anchor = result.fields.get(name_field)
        if not anchor or not anchor.ref:
            continue
        same_page = [
            ctx for ctx in address_ctxs
            if ctx.page.image_key == anchor.ref.image_key
        ]
        if not same_page:
            continue
        # Prefer the address line immediately below the entity name.
        below = [
            ctx for ctx in same_page
            if ctx.primary.line_index > anchor.ref.ocr_index
        ]
        chosen = min(
            below or same_page,
            key=lambda c: (0 if _RE_PIN_CODE.search(c.text) else 1, abs(c.primary.line_index - anchor.ref.ocr_index)),
        )
        # If an adjacent line in the same column sits directly above the PIN line
        # (and below the entity name), prepend it so street/unit + city stay whole.
        addr_text = P.normalize_text(chosen.text)
        above = [
            c for c in same_page
            if c is not chosen
            and anchor.ref.ocr_index < c.primary.line_index < chosen.primary.line_index
            and abs(c.primary.bbox[0] - chosen.primary.bbox[0]) <= 60
            and 0 <= chosen.primary.bbox[1] - c.primary.bbox[3] <= max(24, chosen.primary.height * 1.5)
        ]
        if above:
            prev_line = max(above, key=lambda c: c.primary.line_index)
            addr_text = f"{P.normalize_text(prev_line.text)} {addr_text}"
        result.fields[addr_field] = FieldCandidate(
            value=addr_text,
            normalized_value=addr_text.lower(),
            confidence=_confidence(chosen, 0.72),
            source=ExtractionSource.HEURISTIC,
            ref=chosen.ref(),
            note="Address inferred from the line adjacent to the entity name.",
        )


def _extract_country(ctxs: list[_Context], result: ExtractionResult) -> None:
    cands = []
    for ctx in ctxs:
        m = P.RE_COUNTRY_OF_ORIGIN.search(ctx.text)
        if not m:
            continue
        country = _clean_entity(m["country"])
        if len(country) < 3:
            continue
        cands.append(
            FieldCandidate(
                value=country.title(),
                normalized_value=country.lower(),
                confidence=_confidence(ctx, 0.90),
                ref=ctx.ref(),
            )
        )
    if best := _best(cands):
        result.fields[DF.COUNTRY_OF_ORIGIN] = best


_RE_COMMODITY_GENERIC = re.compile(
    r"\b(?:"
    r"sandwich\s+biscuits?|glucose\s+biscuits?|creme\s+biscuits?|cream\s+biscuits?|"
    r"wafer\s+biscuits?|filled\s+(?:wafer\s+)?biscuits?|filled\s+cookies?|"
    r"potato\s+chips|potato\s+wafers|instant\s+noodles|rolled\s+oats|"
    r"roasted\s*&?\s*salted\s+pistachios|pistachios|biscuits?|cookies?|namkeen|wafers|noodles"
    r")\b",
    re.IGNORECASE,
)


def _extract_generic_name(ctxs: list[_Context], result: ExtractionResult) -> None:
    cands = []
    for ctx in ctxs:
        m = P.RE_GENERIC_NAME.search(ctx.text)
        if not m:
            continue
        name = _clean_entity(m["name"])
        if len(name) < 2:
            continue
        cands.append(
            FieldCandidate(
                value=name,
                normalized_value=name.lower(),
                confidence=_confidence(ctx, 0.93),
                ref=ctx.ref(),
            )
        )
    if best := _best(cands):
        result.fields[DF.GENERIC_NAME] = best
    else:
        # Fallback: detect explicit commodity noun phrases on non-ingredient lines
        # (e.g. "Sandwich Biscuit", "Potato Chips") rather than bare brand words.
        fallback_cands = []
        for ctx in ctxs:
            if ctx.is_adjacent:
                continue
            if re.search(r"\b(?:ingredients?|nutrition|serving|per\s+serve|approx|recipe|cake)\b", ctx.text, re.IGNORECASE):
                continue
            m = _RE_COMMODITY_GENERIC.search(ctx.text)
            if not m:
                continue
            phrase = m.group(0).strip()
            # Prefer multi-word generic descriptions ("Sandwich Biscuit") over single words.
            base = 0.84 if " " in phrase else 0.72
            fallback_cands.append(
                FieldCandidate(
                    value=phrase.title(),
                    normalized_value=phrase.lower(),
                    confidence=_confidence(ctx, base),
                    ref=ctx.ref(),
                    note="Common commodity description detected on package.",
                )
            )
        if best_fb := _best(fallback_cands):
            result.fields[DF.GENERIC_NAME] = best_fb

    _extract_brand_name(ctxs, result)


def _extract_brand_name(ctxs: list[_Context], result: ExtractionResult) -> None:
    """Heuristic: the largest text on the front face is usually the brand."""
    front = [
        ctx for ctx in ctxs
        if not ctx.is_adjacent and ctx.page.category in ("FRONT", "OTHER")
    ]
    if not front:
        front = [ctx for ctx in ctxs if not ctx.is_adjacent]
    if not front:
        return

    def is_plausible_brand(ctx: _Context) -> bool:
        t = ctx.text.strip()
        if len(t) < 3 or len(t) > 36:
            return False
        if any(ch.isdigit() for ch in t) or any(ch in t for ch in (":", "=", "#", "@")):
            return False
        if t.lower().strip(".,;:-") in {"brand", "fssai", "lot", "lot no", "lot no.", "pkd", "mrp"}:
            return False
        return not re.search(
            r"\b(?:mrp|net|qty|quantity|mfg|mfd|best\s*before|consumer|customer|"
            r"care|origin|manufactured|packed|price|ingredients|storage|conditions|"
            r"owner'?s|address|scan|qr\s*code|details|information|jumbo|family|"
            r"pack|saver|combo|offer|value|creative|visualization|flavoured|"
            r"suggest|dunking|extra|free|bonus|the\s+original)\b",
            t, re.IGNORECASE,
        )

    plausible = [c for c in front if is_plausible_brand(c)]
    if not plausible:
        return
    chosen = max(plausible, key=lambda c: c.primary.char_height_px)
    result.fields[DF.BRAND_NAME] = FieldCandidate(
        value=P.normalize_text(chosen.text),
        normalized_value=P.normalize_text(chosen.text).lower(),
        confidence=_confidence(chosen, 0.62),
        source=ExtractionSource.HEURISTIC,
        ref=chosen.ref(),
        note="Largest non-declaration text on the front panel.",
    )


def _extract_consumer_care(ctxs: list[_Context], result: ExtractionResult) -> None:
    """Consumer care needs a contact channel, not just the words 'Consumer Care'."""
    cands = []
    best_email: tuple[str, float, _Context] | None = None
    best_phone: tuple[str, float, _Context] | None = None

    for ctx in ctxs:
        email = P.RE_EMAIL.search(ctx.text)
        phone = P.RE_PHONE.search(ctx.text)
        labelled = bool(P.RE_CONSUMER_CARE_LABEL.search(ctx.text))
        if not (email or phone):
            continue

        parts = []
        if email:
            em = email.group(0)
            parts.append(em)
            em_score = _confidence(ctx, 0.82 if labelled else 0.72)
            if best_email is None or em_score > best_email[1]:
                best_email = (em, em_score, ctx)
        if phone:
            ph = phone.group(0).strip()
            parts.append(ph)
            ph_score = _confidence(ctx, 0.82 if labelled else 0.72)
            if best_phone is None or ph_score > best_phone[1]:
                best_phone = (ph, ph_score, ctx)

        # Strongest when a care label and both channels are present.
        base = 0.70 + (0.12 if labelled else 0.0) + (0.10 if (email and phone) else 0.0)
        cands.append(
            FieldCandidate(
                value=" | ".join(parts),
                normalized_value=" ".join(parts).lower(),
                confidence=_confidence(ctx, min(0.95, base)),
                ref=ctx.ref(),
                note=(
                    f"{'Labelled' if labelled else 'Unlabelled'} contact details "
                    f"({'email' if email else ''}{' + ' if email and phone else ''}"
                    f"{'phone' if phone else ''})."
                ),
            )
        )
    best = _best(cands)
    if best_email and best_phone and not (best and " | " in best.value):
        combined = f"{best_email[0]} | {best_phone[0]}"
        anchor_ctx = best_email[2] if best_email[1] >= best_phone[1] else best_phone[2]
        result.fields[DF.CONSUMER_CARE] = FieldCandidate(
            value=combined,
            normalized_value=f"{best_email[0]} {best_phone[0]}".lower(),
            confidence=round(min(0.95, max(best_email[1], best_phone[1]) + 0.08), 4),
            ref=anchor_ctx.ref(),
            note="Combined email and telephone consumer care channels.",
        )
    elif best:
        result.fields[DF.CONSUMER_CARE] = best


_RELATIVE_DURATION = re.compile(r"\b(?:month|months|year|years|days?)\b", re.IGNORECASE)


def _clean_date_capture(raw: str) -> str:
    """Trim competing label keywords and stray leading words before a date."""
    text = P.RE_DATE_BOUNDARY_KEYWORD.split(P.normalize_text(raw), maxsplit=1)[0].strip(" :;,-.")
    if not text:
        return ""
    for pat in (P.RE_DATE_FULL, P.RE_DATE_NAMED, P.RE_DATE_MONTH_YEAR):
        m = pat.search(text)
        if m and m.start() > 0 and not _RELATIVE_DURATION.search(text):
            prefix = text[: m.start()].strip()
            # Drop stray non-date prefix tokens (e.g. "BO 28/09/26" -> "28/09/26").
            if prefix and not re.search(r"\d", prefix):
                return text[m.start() :].strip()
    return text


def _extract_dates(ctxs: list[_Context], result: ExtractionResult) -> None:
    specs = [
        (P.RE_MFG_DATE, DF.MANUFACTURE_DATE, 0.90),
        (P.RE_BEST_BEFORE, DF.BEST_BEFORE, 0.90),
        (P.RE_IMPORT_DATE, DF.IMPORT_DATE, 0.88),
    ]
    cands_by_field: dict[DF, list[FieldCandidate]] = {}
    for regex, field, base in specs:
        cands = []
        for ctx in ctxs:
            m = regex.search(ctx.text)
            if not m:
                continue
            raw_capture = P.normalize_text(m["value"])
            if P.RE_DATE_BOUNDARY_KEYWORD.search(raw_capture):
                continue
            raw = _clean_date_capture(raw_capture)
            if not raw:
                continue
            parsed, fmt = P.parse_date_value(raw)
            if parsed is None and not _RELATIVE_DURATION.search(raw):
                continue
            # A "Best Before 6 months from packing" style declaration parses to
            # nothing but is still a real declaration, so keep it with a note.
            cands.append(
                FieldCandidate(
                    value=raw,
                    normalized_value=parsed.isoformat() if parsed else "",
                    confidence=_confidence(ctx, base if parsed else base * 0.75),
                    ref=ctx.ref(),
                    note=f"Date format: {fmt}",
                    is_adjacent=ctx.is_adjacent,
                )
            )
        cands_by_field[field] = cands
        if best := _best(cands):
            result.fields[field] = best

    # If BEST_BEFORE and MANUFACTURE_DATE landed on the exact same value/box,
    # prefer a distinct parsed date candidate for BEST_BEFORE when available.
    bb = result.fields.get(DF.BEST_BEFORE)
    mfg = result.fields.get(DF.MANUFACTURE_DATE)
    if bb and mfg and bb.normalized_value and bb.normalized_value == mfg.normalized_value:
        alt = [
            c for c in cands_by_field.get(DF.BEST_BEFORE, [])
            if c.normalized_value and c.normalized_value != mfg.normalized_value
        ]
        if best_alt := _best(alt):
            result.fields[DF.BEST_BEFORE] = best_alt

    _pair_shifted_date_column(pages_from_ctxs(ctxs), result)
    _split_coding_date_pair(ctxs, result)
    _pair_mrp_usp_block(pages_from_ctxs(ctxs), result)


def pages_from_ctxs(ctxs: list[_Context]) -> list[PageOcr]:
    seen: dict[int, PageOcr] = {}
    for ctx in ctxs:
        seen.setdefault(id(ctx.page), ctx.page)
    return list(seen.values())


def _is_date_value_box(box: OcrBox) -> tuple[date, str, str] | None:
    """Return (parsed_date, fmt, cleaned_text) if ``box`` is a standalone date box."""
    txt = P.normalize_text(box.text)
    if not txt or len(txt) > 36:
        return None
    if P.RE_PRICE_CURRENCY.search(txt) or P.RE_MRP_LABELLED.search(txt):
        return None
    parsed, fmt = P.parse_date_value(txt)
    if parsed is None:
        return None
    return parsed, fmt, txt


def _pair_shifted_date_column(pages: list[PageOcr], result: ExtractionResult) -> None:
    """Align stacked date labels (MFG/PKD, USE BY) with a shifted date column to their right."""
    for page in pages:
        mfg_labels = [
            b for b in page.boxes
            if re.search(r"\b(?:mfg|mfd|pkd|packed\s*on|date\s*of\s*packing)\b", b.text, re.IGNORECASE)
            and not _is_date_value_box(b)
        ]
        bb_labels = [
            b for b in page.boxes
            if re.search(r"\b(?:best\s*before|use\s*by|expiry|exp\.?\s*date)\b", b.text, re.IGNORECASE)
            and not _is_date_value_box(b)
        ]
        if not mfg_labels or not bb_labels:
            continue
        lbl_mfg = mfg_labels[0]
        lbl_bb = bb_labels[0]
        # Labels must be stacked in the same left-hand column.
        if abs(lbl_mfg.bbox[0] - lbl_bb.bbox[0]) > max(60, lbl_mfg.width):
            continue
        labels = sorted([(lbl_mfg, DF.MANUFACTURE_DATE), (lbl_bb, DF.BEST_BEFORE)], key=lambda x: x[0].bbox[1])
        lbl_x2 = max(lbl_mfg.bbox[2], lbl_bb.bbox[2])
        lbl_y1 = labels[0][0].bbox[1]
        lbl_y2 = labels[-1][0].bbox[3]
        row_span = max(24, lbl_y2 - lbl_y1)

        date_boxes = []
        for b in page.boxes:
            parsed_info = _is_date_value_box(b)
            if not parsed_info:
                continue
            bx1, by1, bx2, by2 = b.bbox
            if bx1 >= lbl_x2 - 4 and (bx1 - lbl_x2) <= max(250, row_span * 5):
                if by2 >= lbl_y1 - row_span * 1.5 and by1 <= lbl_y2 + row_span * 1.5:
                    date_boxes.append((b, *parsed_info))
        date_boxes.sort(key=lambda item: item[0].bbox[1])
        if len(date_boxes) < 2:
            continue

        # Deduplicate overlapping/repeated dates at the same vertical band.
        dedup_dates = []
        for item in date_boxes:
            if dedup_dates and item[1] == dedup_dates[-1][1] and abs(item[0].bbox[1] - dedup_dates[-1][0].bbox[1]) < 40:
                continue
            dedup_dates.append(item)
        if len(dedup_dates) < 2:
            continue

        # Take the two closest date boxes in the same x-column, ensuring Use By > PKD.
        d0, d1 = dedup_dates[0], dedup_dates[1]
        if abs(d0[0].bbox[0] - d1[0].bbox[0]) > 80:
            continue
        if d0[1] > d1[1] and labels[0][1] is DF.MANUFACTURE_DATE:
            continue

        for (lbl, field), (box, parsed, fmt, txt) in zip(labels, (d0, d1)):
            existing = result.fields.get(field)
            # Allow replacing weak adjacent matches when a shifted 2D column
            # aligns cleanly, or if existing date matches the other date.
            if existing is not None and not existing.is_adjacent:
                continue
            result.fields[field] = FieldCandidate(
                value=txt,
                normalized_value=parsed.isoformat(),
                confidence=round(min(0.92, 0.85 * (0.55 + 0.45 * box.confidence)), 4),
                ref=SourceRef(
                    image_key=page.image_key, ocr_index=box.line_index,
                    bbox=box.bbox, raw_text=box.text, ocr_confidence=box.confidence,
                ),
                note=f"Matched from aligned date column ({fmt}).",
                is_adjacent=True,
            )


def _split_coding_date_pair(ctxs: list[_Context], result: ExtractionResult) -> None:
    """Split '16 NOV26/14 MAY27' coding-window pairs into MFG and BEST_BEFORE."""
    if result.has(DF.MANUFACTURE_DATE) and result.has(DF.BEST_BEFORE):
        return
    for ctx in ctxs:
        if "/" not in ctx.text:
            continue
        # Only split when paired with or adjacent to a coding/date label.
        if not re.search(r"\b(?:mfd|mfg|pkd|use\s*by|best\s*before)\b", ctx.text, re.IGNORECASE) and not ctx.is_adjacent:
            continue
        parts = [p.strip() for p in ctx.text.split("/") if p.strip()]
        if len(parts) < 2:
            continue
        parsed_dates: list[tuple[date, str, str]] = []
        for part in parts:
            cleaned = _clean_date_capture(part)
            d, fmt = P.parse_date_value(cleaned)
            if d is not None:
                parsed_dates.append((d, fmt, cleaned))
        if len(parsed_dates) < 2:
            continue
        parsed_dates.sort(key=lambda item: item[0])
        early_d, early_fmt, early_txt = parsed_dates[0]
        late_d, late_fmt, late_txt = parsed_dates[-1]
        if late_d <= early_d:
            continue
        if not result.has(DF.MANUFACTURE_DATE):
            result.fields[DF.MANUFACTURE_DATE] = FieldCandidate(
                value=early_txt,
                normalized_value=early_d.isoformat(),
                confidence=_confidence(ctx, 0.86),
                ref=ctx.ref(),
                note=f"Extracted earlier date from coding-window pair ({early_fmt}).",
                is_adjacent=ctx.is_adjacent,
            )
        if not result.has(DF.BEST_BEFORE):
            result.fields[DF.BEST_BEFORE] = FieldCandidate(
                value=late_txt,
                normalized_value=late_d.isoformat(),
                confidence=_confidence(ctx, 0.86),
                ref=ctx.ref(),
                note=f"Extracted expiry/best-before date from coding-window pair ({late_fmt}).",
                is_adjacent=ctx.is_adjacent,
            )
        break


def _pair_mrp_usp_block(pages: list[PageOcr], result: ExtractionResult) -> None:
    """Pair 'MRP / (Rs. per g)' declaration blocks with '370.00/(0.80)' or '10.00  0.17/g' boxes."""
    re_mrp_usp_space = re.compile(
        rf"(?<!\d)(?P<mrp>\d[\d,]*\.\d{{2}})\s+(?:₹|rs\.?)?\s*(?P<usp>\d+\.\d{{2}})\s*/\s*(?P<unit>{P._UNIT_ALTERNATION})\b",
        re.IGNORECASE,
    )
    for page in pages:
        mrp_labels = [
            b for b in page.boxes
            if re.search(r"\b(?:m\.?\s?r\.?\s?p\.?|maximum\s+retail\s+price)\b", b.text, re.IGNORECASE)
        ]
        usp_headers = [
            (b, P.RE_USP_UNIT_HEADER.search(P.normalize_text(b.text)))
            for b in page.boxes
        ]
        usp_headers = [(b, m) for b, m in usp_headers if m is not None]

        if not mrp_labels:
            continue

        for box in page.boxes:
            norm = P.normalize_text(box.text)
            m = P.RE_MRP_USP_PAIR.search(norm)
            m2 = None if m else re_mrp_usp_space.search(norm)
            if not m and not m2:
                continue
            bx1, by1, bx2, by2 = box.bbox
            b_cy = (by1 + by2) / 2.0
            # Accept either right-hand or left-hand (180°-rotated) values near an MRP label.
            near_mrp = any(
                (bx1 >= lbl.bbox[2] - 20 or bx2 <= lbl.bbox[0] + 20)
                and abs(b_cy - (lbl.bbox[1] + lbl.bbox[3]) / 2.0) <= max(140, lbl.height * 4)
                for lbl in mrp_labels
            )
            if not near_mrp:
                continue

            hit = m or m2
            mrp_val = P.normalize_number(hit["mrp"])
            usp_val = P.normalize_number(hit["usp"])
            if mrp_val is not None and mrp_val > 0 and not result.has(DF.RETAIL_SALE_PRICE):
                cand = FieldCandidate(
                    value=f"₹{mrp_val:,.2f}",
                    normalized_value=f"{mrp_val:.2f}",
                    confidence=round(min(0.94, 0.90 * (0.55 + 0.45 * box.confidence)), 4),
                    ref=SourceRef(
                        image_key=page.image_key, ocr_index=box.line_index,
                        bbox=box.bbox, raw_text=box.text, ocr_confidence=box.confidence,
                    ),
                    note="Extracted from paired MRP/(USP) declaration block.",
                    is_adjacent=True,
                )
                result.fields[DF.RETAIL_SALE_PRICE] = cand
                if all(c.normalized_value != cand.normalized_value for c in result.price_candidates):
                    result.price_candidates.insert(0, cand)

            if usp_val is not None and usp_val > 0 and not result.has(DF.UNIT_SALE_PRICE):
                unit = P.canonical_unit(m2["unit"]) if m2 else "g"
                if not m2 and usp_headers:
                    best_hdr, best_m = min(
                        usp_headers,
                        key=lambda hm: abs((hm[0].bbox[1] + hm[0].bbox[3]) / 2 - b_cy),
                    )
                    unit = P.canonical_unit(best_m["unit"]) or "g"
                unit = unit or "g"
                result.fields[DF.UNIT_SALE_PRICE] = FieldCandidate(
                    value=f"₹{usp_val:,.2f} per {unit}",
                    normalized_value=f"{usp_val:.2f}|{unit}",
                    confidence=round(min(0.92, 0.88 * (0.55 + 0.45 * box.confidence)), 4),
                    ref=SourceRef(
                        image_key=page.image_key, ocr_index=box.line_index,
                        bbox=box.bbox, raw_text=box.text, ocr_confidence=box.confidence,
                    ),
                    note="Extracted from paired MRP/(USP) declaration block.",
                    is_adjacent=True,
                )
            break


def reconcile_future_mfg_date(result: ExtractionResult, pages: list[PageOcr]) -> bool:
    """If MANUFACTURE_DATE is in the future and BEST_BEFORE is missing, recover earlier date."""
    mfg = result.fields.get(DF.MANUFACTURE_DATE)
    if mfg is None or result.has(DF.BEST_BEFORE):
        return False
    mfg_date, mfg_fmt = P.parse_date_value(mfg.value)
    if mfg_date is None or mfg_date <= date.today() + timedelta(days=30):
        return False

    # Look for an earlier valid date box on the package (preferring the same page/column).
    candidates = []
    for page in pages:
        if page.category == "ECOMMERCE_LISTING":
            continue
        for box in page.boxes:
            parsed_info = _is_date_value_box(box)
            if not parsed_info:
                continue
            d, fmt, txt = parsed_info
            if d < mfg_date and d <= date.today() + timedelta(days=30):
                same_page = 0 if (mfg.ref and page.image_key == mfg.ref.image_key) else 1
                candidates.append((same_page, box, d, fmt, txt))
    if not candidates:
        return False
    _, best_box, best_d, best_fmt, best_txt = min(candidates, key=lambda item: (item[0], -item[2].toordinal()))
    page_key = mfg.ref.image_key if mfg.ref else pages[0].image_key
    result.fields[DF.BEST_BEFORE] = FieldCandidate(
        value=mfg.value,
        normalized_value=mfg_date.isoformat(),
        confidence=mfg.confidence,
        source=mfg.source,
        ref=mfg.ref,
        note=f"Future date '{mfg.value}' reassigned to Best Before ({mfg_fmt}).",
        is_adjacent=mfg.is_adjacent,
    )
    result.fields[DF.MANUFACTURE_DATE] = FieldCandidate(
        value=best_txt,
        normalized_value=best_d.isoformat(),
        confidence=0.80,
        source=ExtractionSource.REGEX,
        ref=SourceRef(
            image_key=page_key, ocr_index=best_box.line_index,
            bbox=best_box.bbox, raw_text=best_box.text, ocr_confidence=best_box.confidence,
        ),
        note=f"Recovered earlier manufacture/packing date ({best_fmt}).",
        is_adjacent=True,
    )
    return True

    # "Packed on" feeds the packing-date field as well as manufacture date.
    if DF.MANUFACTURE_DATE in result.fields:
        for ctx in ctxs:
            if re.search(r"pack(?:ed|ing)\s*(?:on|date)|pkd", ctx.text, re.IGNORECASE):
                m = P.RE_MFG_DATE.search(ctx.text)
                if m and not P.RE_DATE_BOUNDARY_KEYWORD.search(m["value"]):
                    raw = _clean_date_capture(m["value"])
                    parsed, fmt = P.parse_date_value(raw)
                    if parsed is not None:
                        result.fields[DF.PACKING_DATE] = FieldCandidate(
                            value=raw,
                            normalized_value=parsed.isoformat(),
                            confidence=_confidence(ctx, 0.88),
                            ref=ctx.ref(),
                            note=f"Date format: {fmt}",
                            is_adjacent=ctx.is_adjacent,
                        )
                        break


def reconcile_swapped_dates(result: ExtractionResult) -> bool:
    """Interchange BEST_BEFORE and MANUFACTURE/PACKING_DATE if chronological order is inverted."""
    bb = result.fields.get(DF.BEST_BEFORE)
    if bb is None:
        return False
    bb_date, _ = P.parse_date_value(bb.value)
    if bb_date is None:
        return False

    for prod_field in (DF.MANUFACTURE_DATE, DF.PACKING_DATE):
        prod = result.fields.get(prod_field)
        if prod is None:
            continue
        prod_date, _ = P.parse_date_value(prod.value)
        if prod_date is not None and bb_date < prod_date:
            swap_note = (
                f"Detected best-before date ({bb.value}) preceded {prod_field.label.lower()} "
                f"({prod.value}); dates were automatically interchanged for inspector review."
            )
            result.fields[DF.BEST_BEFORE] = FieldCandidate(
                value=prod.value,
                normalized_value=prod_date.isoformat(),
                confidence=min(bb.confidence, prod.confidence),
                source=prod.source,
                ref=prod.ref,
                note=swap_note,
                is_adjacent=prod.is_adjacent,
            )
            result.fields[prod_field] = FieldCandidate(
                value=bb.value,
                normalized_value=bb_date.isoformat(),
                confidence=min(bb.confidence, prod.confidence),
                source=bb.source,
                ref=bb.ref,
                note=swap_note,
                is_adjacent=bb.is_adjacent,
            )
            result.dates_interchanged = True
            result.notes.append(swap_note)
            return True
    return False


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def extract_declarations(pages: list[PageOcr]) -> ExtractionResult:
    """Run the full deterministic extraction over every OCR'd page."""
    result = ExtractionResult()
    package_pages = [p for p in pages if p.category != "ECOMMERCE_LISTING"]
    target = package_pages or pages
    if not target:
        result.notes.append("No OCR text was available for extraction.")
        return result

    ctxs = _contexts(target)

    _extract_mrp(ctxs, result)
    _extract_net_quantity(ctxs, result)
    _extract_unit_sale_price(ctxs, result)
    _extract_entities(ctxs, result)
    _extract_country(ctxs, result)
    _extract_generic_name(ctxs, result)
    _extract_consumer_care(ctxs, result)
    _extract_dates(ctxs, result)
    reconcile_swapped_dates(result)

    for page in target:
        result.scripts |= P.detect_script(page.text)

    if len(result.price_candidates) > 1:
        values = ", ".join(c.value for c in result.price_candidates[:4])
        result.notes.append(f"Multiple price-like values detected: {values}")

    return result
