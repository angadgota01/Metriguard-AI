"""Regular-expression library for Indian packaged-commodity labels.

This is the deterministic backbone of interpretation. It runs with no network
access and no model weights, so the product remains fully functional when the
optional LLM assist is disabled.

Patterns are deliberately tolerant of OCR noise: ``Rs``/``Rs.``/``INR``/``₹``,
``0``/``O`` confusion in prices, and the many abbreviations of "manufactured"
seen in the field (``Mfd``, ``Mfg``, ``Manf``, ``MFD BY``).
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date

# --------------------------------------------------------------------------- #
# Normalisation helpers
# --------------------------------------------------------------------------- #
#: Characters OCR commonly substitutes inside numeric runs.
_DIGIT_LOOKALIKES = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "|": "1", "S": "5"})

CURRENCY_TOKENS = ("₹", "rs", "rs.", "inr", "rupees", "rupee")
_RUPEE_PREFIX = r"(?:₹|\b(?:rs\.?|inr|rupees?))"

#: Abbreviated month names, used by both date parsing and the date-lookalike
#: guard that stops "Mfg Date: 03/2026" being read as a manufacturer name.
_MONTH_NAMES = (
    "jan", "feb", "mar", "apr", "may", "jun",
    "jul", "aug", "sep", "oct", "nov", "dec",
)


def normalize_text(text: str) -> str:
    """Collapse whitespace and normalise unicode for stable matching."""
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("₹", "₹")
    return re.sub(r"\s+", " ", text).strip()


def normalize_number(raw: str) -> float | None:
    """Parse a price/quantity numeral, repairing common OCR digit confusions."""
    if not raw:
        return None
    cleaned = raw.strip().translate(_DIGIT_LOOKALIKES)
    # Strip Indian digit grouping (1,20,000.50) but keep the decimal point.
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
    cleaned = re.sub(r"[^0-9.]", "", cleaned)
    if not cleaned or cleaned.count(".") > 1:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# Units (Rule 6(1)(c) - standard units of weight and measure)
# --------------------------------------------------------------------------- #
#: Canonical unit -> accepted OCR spellings.
UNIT_ALIASES: dict[str, tuple[str, ...]] = {
    "g": ("g", "gm", "gms", "gram", "grams", "grm"),
    "kg": ("kg", "kgs", "kilogram", "kilograms", "kilo"),
    "mg": ("mg", "milligram", "milligrams"),
    "ml": ("ml", "mls", "millilitre", "milliliter", "millilitres", "milliliters"),
    "l": ("l", "ltr", "ltrs", "litre", "liter", "litres", "liters"),
    "cm": ("cm", "centimetre", "centimeter", "centimetres", "centimeters"),
    "m": ("m", "metre", "meter", "metres", "meters"),
    "mm": ("mm", "millimetre", "millimeter"),
    "n": ("n", "no", "nos", "number", "pieces", "pcs", "pc", "units", "unit", "count"),
}

#: Units that satisfy Rule 6(1)(c) as standard units of weight/measure or number.
STANDARD_UNITS = set(UNIT_ALIASES.keys())

#: Non-standard units still seen on packaging - flagged under LM-PC-006.
NON_STANDARD_UNITS = {
    "oz", "ounce", "ounces", "lb", "lbs", "pound", "pounds",
    "fl oz", "floz", "gallon", "gallons", "pint", "quart", "inch", "inches", "ft", "feet",
}

_ALIAS_TO_CANONICAL: dict[str, str] = {
    alias: canonical
    for canonical, aliases in UNIT_ALIASES.items()
    for alias in aliases
}


def canonical_unit(raw: str) -> str | None:
    """Map an observed unit spelling onto its canonical symbol."""
    return _ALIAS_TO_CANONICAL.get((raw or "").strip().lower().rstrip("."))


_UNIT_ALTERNATION = "|".join(
    sorted((re.escape(a) for a in _ALIAS_TO_CANONICAL), key=len, reverse=True)
)
_NONSTD_ALTERNATION = "|".join(
    sorted((re.escape(u) for u in NON_STANDARD_UNITS), key=len, reverse=True)
)

# --------------------------------------------------------------------------- #
# Field patterns
# --------------------------------------------------------------------------- #
RE_MRP_LABELLED = re.compile(
    r"(?:m\.?\s?r\.?\s?p\.?|maximum\s+retail\s+price|retail\s+sale\s+price|max\.?\s+retail\s+price)"
    r"[^0-9₹]{0,24}"
    rf"(?:{_RUPEE_PREFIX})?\s*"
    r"(?P<amount>\d[\d,]*(?:\.\d{1,2})?)\b(?!(?:\s*[/\-]\s*\d))",
    re.IGNORECASE,
)

RE_PRICE_CURRENCY = re.compile(
    rf"(?:{_RUPEE_PREFIX})\s*(?P<amount>\d[\d,]*(?:\.\d{{1,2}})?)\b(?!(?:\s*[/\-]\s*\d))",
    re.IGNORECASE,
)

RE_PER_UNIT_SUFFIX = re.compile(
    rf"^\s*(?:per|/)\s*(?:{_UNIT_ALTERNATION})\b",
    re.IGNORECASE,
)

RE_INCLUSIVE_TAXES = re.compile(
    r"(?:incl(?:usive|\.)?[.,\s]*(?:of)?[.,\s]*all\s*t(?:ax(?:es)?)?\b"
    r"|all\s*tax(?:es)?[)\s.,]*\(?incl(?:usive|\.)?(?:[.,\s]*of)?)",
    re.IGNORECASE,
)

RE_NET_QUANTITY_LABELLED = re.compile(
    r"net\s*(?:qty\.?|quantity|wt\.?|weight|vol\.?|volume|content[s]?)"
    r"[^0-9]{0,20}"
    rf"(?P<amount>\d[\d,]*(?:\.\d+)?)\s*(?P<unit>{_UNIT_ALTERNATION})\b",
    re.IGNORECASE,
)

RE_QUANTITY_BARE = re.compile(
    rf"(?<![\w.])(?P<amount>\d[\d,]*(?:\.\d+)?)\s*(?P<unit>{_UNIT_ALTERNATION})(?![\w])",
    re.IGNORECASE,
)

RE_QUANTITY_NONSTANDARD = re.compile(
    rf"(?<![\w.])(?P<amount>\d[\d,]*(?:\.\d+)?)\s*(?P<unit>{_NONSTD_ALTERNATION})(?![\w])",
    re.IGNORECASE,
)

RE_UNIT_SALE_PRICE = re.compile(
    r"(?:unit\s*(?:sale\s*)?price[^0-9₹]{0,20}"
    rf"(?:{_RUPEE_PREFIX})?\s*(?P<amount>\d[\d,]*(?:\.\d{{1,2}})?)"
    rf"\s*(?:per|/)\s*(?P<unit>{_UNIT_ALTERNATION})\b"
    rf"|(?:{_RUPEE_PREFIX})\s*(?P<amount2>\d[\d,]*(?:\.\d{{1,2}})?)"
    rf"\s*(?:per|/)\s*(?P<unit2>{_UNIT_ALTERNATION})\b)",
    re.IGNORECASE,
)

#: Paired MRP/(USP) value such as "370.00/(0.80)" or "20.00 / (0.99)".
RE_MRP_USP_PAIR = re.compile(
    r"(?<!\d)(?P<mrp>\d[\d,]*(?:\.\d{1,2})?)\s*/\s*\(\s*(?:₹|rs\.?)?\s*(?P<usp>\d+(?:\.\d{1,2})?)\s*\)",
    re.IGNORECASE,
)

#: Header/label indicating the unit for a paired USP such as "(Rs. per g)" or "(Rs.perg)".
RE_USP_UNIT_HEADER = re.compile(
    rf"\(\s*(?:rs\.?|inr|₹)\s*(?:per|/)\s*(?P<unit>{_UNIT_ALTERNATION})\s*\)",
    re.IGNORECASE,
)

# "by" is required after an abbreviation, otherwise "Mfg Date: 03/2026" would
# be captured as a manufacturer name. Bare nouns need an explicit separator.
RE_MANUFACTURER = re.compile(
    r"(?:"
    r"(?:manufactured|manufacture|mfd|mfg|manf|mftd|marketed|mktd)\s*"
    r"(?:(?:and|&)\s*(?:packed|marketed|distributed)\s*)?by\b"
    r"|manufacturer|mfr\.?"
    r")\s*[:\-]?\s*(?P<name>[^\n]{3,120})",
    re.IGNORECASE,
)

RE_PACKER = re.compile(
    r"(?:(?:packed|pkd)\s*(?:(?:and|&)\s*(?:marketed|distributed)\s*)?by\b|packer)"
    r"\s*[:\-]?\s*(?P<name>[^\n]{3,120})",
    re.IGNORECASE,
)

#: A captured "name" that is really a date fragment - used to reject false hits.
RE_LOOKS_LIKE_DATE = re.compile(
    r"^\s*(?:date|on)?\s*[:\-.]?\s*(?:\d{1,4}\s*[/\-.]\s*\d{1,4}"
    rf"|(?:{'|'.join(_MONTH_NAMES)})[a-z]*\.?,?\s*\d{{2,4}})\s*$",
    re.IGNORECASE,
)

RE_IMPORTER = re.compile(
    r"(?:imported(?:\s*(?:,|&|and)\s*(?:processed|packed|marketed|distributed))*\s*by\b"
    r"|importer(?:\s*name)?)\s*[:\-]?\s*(?P<name>[^\n]{3,120})",
    re.IGNORECASE,
)

RE_COUNTRY_OF_ORIGIN = re.compile(
    r"\b(?:country\s*of\s*origin|made\s*in|product\s*of|origin)\b\s*[:\-]?\s*"
    r"(?P<country>[A-Za-z][A-Za-z .\-]{2,40})",
    re.IGNORECASE,
)

RE_GENERIC_NAME = re.compile(
    r"(?:generic\s*name|common\s*name|commodity|product\s*name|name\s*of\s*commodity)"
    r"\s*[:\-]\s*(?P<name>[^\n]{2,80})",
    re.IGNORECASE,
)

RE_CONSUMER_CARE_LABEL = re.compile(
    r"(?:consumer\s*care|customer\s*care|consumer\s*complaint|customer\s*service|"
    r"for\s*(?:any\s*)?(?:queries|complaints)|helpline|toll\s*free)",
    re.IGNORECASE,
)

RE_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")

#: Indian consumer-care numbers: 1800-series toll-free, +91 mobiles, landlines.
#: Excludes 13-digit EAN barcodes (890...) and 14-digit FSSAI license numbers (00.../100...).
RE_PHONE = re.compile(
    r"(?:(?<!\d)\+91[\-\s]?[6-9]\d{4}[\-\s]?\d{5}\b"
    r"|(?<!\d)\+91[\-\s]?[6-9]\d{2}[\-\s]?\d{3}[\-\s]?\d{4}\b"
    r"|\b(?!890\d{7,})(?:91[\-\s]?)?[6-9]\d{4}[\-\s]?\d{5}\b"
    r"|\b(?!890\d{7,})(?:91[\-\s]?)?[6-9]\d{2}[\-\s]?\d{3}[\-\s]?\d{4}\b"
    r"|(?<!\d)1800[\-\s]?\d{2,4}[\-\s]?\d{3,4}(?:[\-\s]?\d{2,4})?\b"
    r"|\b0[1-9]\d{1,3}[\-\s]\d{6,8}\b)"
)

RE_MFG_DATE = re.compile(
    r"(?:date\s*of\s*mfg|mfg\.?\s*date|date\s*of\s*packing|pkd[\s.,]*code|pkd\.?\s*date|"
    r"mfg|mfd|manufactured|manufacturing|packed\s*on|pkd)"
    r"(?:\s*[.,]?\s*(?:date|code|on))?\s*[:\-.,]{0,4}\s*(?P<value>[0-9A-Za-z][0-9A-Za-z /\-.,]{3,28})",
    re.IGNORECASE,
)

RE_BEST_BEFORE = re.compile(
    r"(?:best\s*before|use\s*by|expiry|exp\.?\s*date|expires\s*on|best\s*used\s*before)"
    r"\s*[:\-.]{0,3}\s*(?P<value>[0-9A-Za-z][0-9A-Za-z /\-.]{2,40})",
    re.IGNORECASE,
)

RE_IMPORT_DATE = re.compile(
    r"(?:date\s*of\s*import|imported\s*on|import\s*date)\s*[:\-.]{0,3}\s*"
    r"(?P<value>[0-9A-Za-z][0-9A-Za-z /\-.]{3,24})",
    re.IGNORECASE,
)

#: Competing declaration keywords that a date value capture must never cross.
RE_DATE_BOUNDARY_KEYWORD = re.compile(
    r"\b(?:best\s*before|use\s*by|expiry|exp\.?\s*date|expires\s*on|best\s*used\s*before|"
    r"mfg\.?\s*date|mfd|manufactured|packed\s*on|pkd\.?\s*code|pkd|"
    r"m\.?\s?r\.?\s?p\.?|net\s*(?:qty|quantity|wt|weight))\b",
    re.IGNORECASE,
)

# Date value formats: MM/YYYY, MM-YY, DD/MM/YYYY, MON YYYY.
RE_DATE_MONTH_YEAR = re.compile(r"\b(?P<month>\d{1,2})\s*[/\-.]\s*(?P<year>\d{2,4})\b")
RE_DATE_FULL = re.compile(
    r"\b(?P<day>\d{1,2})\s*[/\-.]\s*(?P<month>\d{1,2})\s*[/\-.]\s*(?P<year>\d{2,4})\b"
)
RE_DATE_NAMED = re.compile(
    rf"\b(?P<mon>{'|'.join(_MONTH_NAMES)})[a-z]*\.?,?\s*(?P<year>\d{{2,4}})\b",
    re.IGNORECASE,
)

RE_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
RE_LATIN = re.compile(r"[A-Za-z]")


# --------------------------------------------------------------------------- #
# Date parsing
# --------------------------------------------------------------------------- #
def _expand_year(year: int) -> int:
    """Expand a 2-digit year. 70-99 -> 1900s, otherwise 2000s."""
    if year >= 100:
        return year
    return 1900 + year if year >= 70 else 2000 + year


def parse_date_value(raw: str) -> tuple[date | None, str]:
    """Parse a label date into (date, format_description).

    Day defaults to 1 when only month/year are declared - Rule 6(1)(d) requires
    only the month and year of manufacture, so a month/year declaration is
    complete, not deficient.
    """
    text = normalize_text(raw)
    if not text:
        return None, "empty"

    if m := RE_DATE_FULL.search(text):
        d, mo, y = int(m["day"]), int(m["month"]), _expand_year(int(m["year"]))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            try:
                return date(y, mo, d), "DD/MM/YYYY"
            except ValueError:
                return None, "invalid-day"

    if m := RE_DATE_NAMED.search(text):
        mo = _MONTH_NAMES.index(m["mon"][:3].lower()) + 1
        return date(_expand_year(int(m["year"])), mo, 1), "MON YYYY"

    if m := RE_DATE_MONTH_YEAR.search(text):
        mo, raw_y = int(m["month"]), m["year"]
        sep = text[m.start("month") + len(m["month"]) : m.start("year")].strip()
        # A dot-separated decimal like "10.00" is a price/number, not MM.YY unless
        # the 2-digit year is in a plausible manufacturing/expiry window (18..39).
        if sep == "." and len(raw_y) == 2 and not (18 <= int(raw_y) <= 39):
            return None, "unrecognised"
        y = _expand_year(int(raw_y))
        if 1 <= mo <= 12:
            return date(y, mo, 1), "MM/YYYY"
        return None, "invalid-month"

    if m := re.search(r"\b(?P<year>20\d{2})\b", text):
        return date(int(m["year"]), 1, 1), "YYYY-only"

    return None, "unrecognised"


def detect_script(text: str) -> set[str]:
    """Identify which scripts appear in the text (Rule 9(4) language check)."""
    scripts: set[str] = set()
    if RE_LATIN.search(text):
        scripts.add("Latin")
    if RE_DEVANAGARI.search(text):
        scripts.add("Devanagari")
    return scripts
