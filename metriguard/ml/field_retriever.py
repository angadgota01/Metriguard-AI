"""Custom self-made ML model for retrieving declaration fields and values.

Trained from scratch on synthetic and augmented Indian packaged-commodity
label lines using character/word n-gram TF-IDF features and a multinomial
Logistic Regression classifier.

Replaces the external pretrained LLM assist (``GeminiProvider``) so the entire
field-retrieval pipeline runs locally with zero external API dependencies.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import joblib

from ..core.enums import DeclarationField as DF
from ..core.enums import ExtractionSource

logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).resolve().parent / "models" / "field_retriever.joblib"

#: Minimum classifier probability required to accept a field prediction.
MIN_FIELD_CONFIDENCE = 0.42

#: Non-declaration label for lines such as watermarks, ingredients, or storage.
NONE_LABEL = "NONE"

#: Regexes used only to strip the field prefix once the ML model has classified
#: a line as belonging to a specific ``DeclarationField``.
_PREFIX_STRIPPERS: dict[str, re.Pattern[str]] = {
    DF.GENERIC_NAME.value: re.compile(
        r"^(?:common(?:\s*(?:or|/)\s*generic)?\s*name|generic\s*name|name\s*of\s*commodity|"
        r"commodity(?:\s*name)?|product(?:\s*name|\s*description)?|item\s*name|description)"
        r"\s*[:\-]?\s*", re.I
    ),
    DF.BRAND_NAME.value: re.compile(
        r"^(?:brand\s*name|brand)\s*[:\-]?\s*", re.I
    ),
    DF.NET_QUANTITY.value: re.compile(
        r"^(?:net\s*(?:qty|quantity|wt|weight|vol|volume|contents?)|"
        r"quantity|weight|contents?)\s*[:\-]?\s*",
        re.I,
    ),
    DF.RETAIL_SALE_PRICE.value: re.compile(
        r"^(?:maximum\s*retail\s*price|m\.?r\.?p\.?|retail\s*sale\s*price|price)"
        r"\s*[:\-]?\s*",
        re.I,
    ),
    DF.UNIT_SALE_PRICE.value: re.compile(
        r"^(?:unit\s*sale\s*price|usp|price\s*per\s*unit)\s*[:\-]?\s*", re.I
    ),
    DF.MANUFACTURER_NAME.value: re.compile(
        r"^(?:manufactured\s*by|mfd\.?\s*by|mfg\.?\s*by|manf\.?\s*by|"
        r"manufacturer(?:\s*name)?|marketed\s*by)\s*[:\-]?\s*",
        re.I,
    ),
    DF.PACKER_NAME.value: re.compile(
        r"^(?:packed\s*by|pkd\.?\s*by|packer(?:\s*name)?)\s*[:\-]?\s*", re.I
    ),
    DF.IMPORTER_NAME.value: re.compile(
        r"^(?:imported\s*(?:and\s*marketed\s*)?by|importer(?:\s*name)?)"
        r"\s*[:\-]?\s*",
        re.I,
    ),
    DF.MANUFACTURE_DATE.value: re.compile(
        r"^(?:date\s*of\s*(?:manufacture|mfg|mfd)|mfg\.?\s*date|mfd\.?\s*date|"
        r"manufactured\s*on|mfg\.?|mfd\.?)\s*[:\-]?\s*",
        re.I,
    ),
    DF.PACKING_DATE.value: re.compile(
        r"^(?:date\s*of\s*packing|pkd\.?\s*date|packed\s*on|pkd\.?)\s*[:\-]?\s*",
        re.I,
    ),
    DF.IMPORT_DATE.value: re.compile(
        r"^(?:date\s*of\s*imp(?:ort|\.)?|imp(?:ort|\.)?\s*date|imported\s*on|"
        r"month\s*(?:&|and)\s*year\s*of\s*import|doi)\s*[:\-]?\s*",
        re.I,
    ),
    DF.BEST_BEFORE.value: re.compile(
        r"^(?:best\s*before|use\s*by|expiry\s*date|exp\.?\s*date|exp\.?)"
        r"\s*[:\-]?\s*",
        re.I,
    ),
    DF.CONSUMER_CARE.value: re.compile(
        r"^(?:consumer\s*care(?:\s*details)?|customer\s*care|"
        r"for\s*(?:feedback|complaints?)\s*contact|helpline)\s*[:\-]?\s*",
        re.I,
    ),
    DF.COUNTRY_OF_ORIGIN.value: re.compile(
        r"^(?:country\s*of\s*origin|origin|made\s*in|product\s*of)\s*[:\-]?\s*",
        re.I,
    ),
}


@dataclass
class FieldPrediction:
    field_name: str
    value: str
    confidence: float
    raw_text: str


@dataclass
class FieldRetrieverResult:
    used: bool = False
    model_name: str = "CustomML-FieldRetriever-v2"
    filled_fields: list[str] = field(default_factory=list)
    predictions: list[FieldPrediction] = field(default_factory=list)
    elapsed_ms: int = 0
    error: str = ""


class CustomFieldRetriever:
    """Custom-trained TF-IDF + LogisticRegression field & value extractor."""

    def __init__(self, model_path: Path | None = None) -> None:
        path = model_path or MODEL_PATH
        if not path.exists():
            raise FileNotFoundError(
                f"Custom field retriever model not found at {path}. "
                "Run `python -m metriguard.ml.train` to train it."
            )
        self._pipeline = joblib.load(path)

    def predict_line(self, text: str) -> tuple[str, float]:
        """Classify a single OCR line into a DeclarationField name or NONE."""
        cleaned = (text or "").strip()
        if not cleaned:
            return NONE_LABEL, 0.0
        probs = self._pipeline.predict_proba([cleaned])[0]
        idx = int(probs.argmax())
        label = str(self._pipeline.classes_[idx])
        return label, float(probs[idx])

    @staticmethod
    def extract_value(field_name: str, text: str) -> str:
        """Extract the field's value from the classified line."""
        cleaned = (text or "").strip()
        stripper = _PREFIX_STRIPPERS.get(field_name)
        if stripper is not None:
            stripped = stripper.sub("", cleaned).strip(" :;-")
            # If the line is purely a label prefix with no value (e.g. "PKD.:"),
            # return "" rather than returning the prefix itself as the value.
            if stripped != cleaned.strip(" :;-"):
                return stripped
        if ":" in cleaned:
            _, _, rhs = cleaned.partition(":")
            return rhs.strip()
        return cleaned

    def retrieve_from_lines(
        self,
        lines: list[str],
        min_confidence: float = MIN_FIELD_CONFIDENCE,
    ) -> dict[DF, FieldPrediction]:
        """Predict fields & values across a sequence of OCR lines."""
        best: dict[DF, FieldPrediction] = {}
        for line in lines:
            label, conf = self.predict_line(line)
            if label == NONE_LABEL or conf < min_confidence:
                continue
            try:
                df = DF(label)
            except ValueError:
                continue
            value = self.extract_value(label, line)
            if not value:
                continue
            prev = best.get(df)
            if prev is None or conf > prev.confidence:
                best[df] = FieldPrediction(
                    field_name=label,
                    value=value,
                    confidence=conf,
                    raw_text=line,
                )
        return best


_CACHED_RETRIEVER: CustomFieldRetriever | None = None


def get_field_retriever() -> CustomFieldRetriever | None:
    """Return a cached CustomFieldRetriever, or None if not yet trained."""
    global _CACHED_RETRIEVER
    if _CACHED_RETRIEVER is None and MODEL_PATH.exists():
        _CACHED_RETRIEVER = CustomFieldRetriever(MODEL_PATH)
    return _CACHED_RETRIEVER


#: Fields whose value must contain a numeral to be meaningful.
_NUMERIC_FIELDS = {
    DF.NET_QUANTITY, DF.RETAIL_SALE_PRICE, DF.UNIT_SALE_PRICE,
    DF.MANUFACTURE_DATE, DF.PACKING_DATE, DF.IMPORT_DATE,
}
_RE_QTY_VALUE = re.compile(r"\d[\d,]*(?:\.\d+)?\s*(?:g|gm|gms|kg|ml|l|ltr|pcs|units?|n)\b", re.I)
_RE_NUTRITION_LINE = re.compile(
    r"\b(?:serving|energy|kcal|protein|carbohydrate|sugar|fat|sodium|cholesterol|calcium|vitamin|rda)\b",
    re.I,
)
_RE_USP_VALUE = re.compile(r"(?:₹|rs\.?|inr|\bper\s*(?:g|kg|ml|l|unit|n)\b)", re.I)
_RE_RELATIVE_DURATION = re.compile(r"\b(?:months?|years?|days?)\b", re.I)
_RE_EMPTY_PREFIX_ONLY = re.compile(
    r"^(?:pkd\.?|mfd\.?|mfg\.?|marketed\s*by|manufactured\s*(?:by|for)|packed\s*by|"
    r"imported\s*by|use\s*by|best\s*before|m\.?r\.?p\.?|net\s*(?:wt|qty|weight|quantity)|"
    r"contact\s*information|item\s*type\s*name|brand|fssai|lot\s*no\.?)$",
    re.I,
)
_ENTITY_NOISE = re.compile(
    r"\b(?:scan\s+the\s+barcode|smart\s+consumer|contact\s+information|for\s+code|write\s+to\s+mumbai)\b",
    re.I,
)


def _value_is_plausible(df: DF, value: str, raw_text: str = "") -> bool:
    """Reject retrieved values that cannot be a declaration of this field."""
    from ..interpretation import patterns as P

    value = (value or "").strip()
    if not value or _RE_EMPTY_PREFIX_ONLY.match(value.strip(" .:-")):
        return False
    if df in _NUMERIC_FIELDS and not re.search(r"\d", value):
        return False
    if df is DF.NET_QUANTITY:
        if _RE_NUTRITION_LINE.search(raw_text or value):
            return False
        return bool(_RE_QTY_VALUE.search(value))
    if df is DF.RETAIL_SALE_PRICE:
        if P.parse_date_value(value)[0] is not None:
            return False
        digits = re.sub(r"\D", "", value)
        if "." not in value and len(digits) >= 6:
            return False
        return True
    if df is DF.UNIT_SALE_PRICE:
        return bool(_RE_USP_VALUE.search(value)) and bool(re.search(r"\b(?:per|/)\s*[a-z]+\b", value, re.I))
    if df in (DF.MANUFACTURER_NAME, DF.PACKER_NAME, DF.IMPORTER_NAME):
        if _ENTITY_NOISE.search(value) or P.RE_LOOKS_LIKE_DATE.match(value) or P.RE_PRICE_CURRENCY.search(value):
            return False
        letters = sum(c.isalpha() for c in value)
        return letters >= 4 and letters / max(1, len(value)) >= 0.45
    if df in (DF.MANUFACTURE_DATE, DF.PACKING_DATE, DF.IMPORT_DATE):
        return P.parse_date_value(value)[0] is not None
    if df is DF.BEST_BEFORE:
        return P.parse_date_value(value)[0] is not None or bool(_RE_RELATIVE_DURATION.search(value))
    if df is DF.CONSUMER_CARE:
        return bool(P.RE_EMAIL.search(value) or P.RE_PHONE.search(value))
    if df is DF.COUNTRY_OF_ORIGIN:
        low = value.lower().strip(" .:-")
        if low in {"item type name", "made with the world's"} or len(value) > 35:
            return False
        return all(c.isalpha() or c in " .-" for c in value) and len(value) >= 3
    if df in (DF.MANUFACTURER_ADDRESS, DF.PACKER_ADDRESS, DF.IMPORTER_ADDRESS):
        if re.match(r"^\s*(?:by\s*:|mfd|mktd|pkd|manufactured|packed|imported)", raw_text or value, re.I):
            return False
        if not re.search(r"\b(?:plot|road|rd|street|st|lane|floor|tower|building|centre|center|nagar|sector|phase|area|estate|midc|mumbai|delhi|bengaluru|kolkata|chennai|pune|hyderabad|\d{6})\b", value, re.I):
            return False
    if df is DF.GENERIC_NAME:
        if value.startswith("*") or len(value) < 4 or len(value) > 60:
            return False
        if any(c in value for c in ("@", "#", "=")):
            return False
        # Do not infer Generic Name from a single unlabelled front-panel flavour
        # word like "CHOCOLATE" unless the raw line carried a declaration prefix.
        has_prefix = bool(_PREFIX_STRIPPERS[DF.GENERIC_NAME.value].search(raw_text or ""))
        if not has_prefix and len(value.split()) < 2:
            return False
    if df is DF.BRAND_NAME:
        if len(value) < 2 or len(value) > 32 or any(c.isdigit() for c in value):
            return False
        if any(c in value for c in (":", "=", "#", "@")):
            return False
        if re.search(r"\b(?:storage|conditions|temperature|details|information|owner|scan|code)\b", value, re.I):
            return False
    return True


def apply_custom_field_retriever(result, pages) -> FieldRetrieverResult:
    """Fill any fields missed by deterministic patterns using the custom ML model.

    Never overwrites higher-confidence deterministic matches.
    """
    import time
    from ..interpretation.extractor import FieldCandidate, SourceRef

    started = time.perf_counter()
    outcome = FieldRetrieverResult()

    retriever = get_field_retriever()
    if retriever is None:
        outcome.error = "Custom field retriever model has not been trained yet."
        return outcome

    outcome.used = True
    # Map each line (and adjacent 2-box pairs on the same page) back to its
    # OcrBox for pixel provenance.
    line_refs: list[tuple[str, SourceRef]] = []
    for page in pages:
        non_empty = [b for b in page.boxes if b.text.strip()]
        for idx, box in enumerate(non_empty):
            txt = box.text.strip()
            ref = SourceRef(
                image_key=page.image_key,
                ocr_index=box.line_index,
                bbox=box.bbox,
                raw_text=box.text,
            )
            line_refs.append((txt, ref))
            # Also evaluate adjacent next box joined as a single candidate
            # (handles multi-column / multi-line "Net Quantity:" + "200 g").
            if idx + 1 < len(non_empty) and len(txt) <= 40:
                nxt = non_empty[idx + 1]
                nxt_txt = nxt.text.strip()
                if nxt_txt and len(nxt_txt) <= 60:
                    joined = f"{txt} {nxt_txt}"
                    line_refs.append((
                        joined,
                        SourceRef(
                            image_key=page.image_key,
                            ocr_index=nxt.line_index,
                            bbox=nxt.bbox,
                            raw_text=joined,
                        ),
                    ))

    if not line_refs:
        outcome.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return outcome

    preds = retriever.retrieve_from_lines([t for t, _ in line_refs])
    ref_by_text = {t: ref for t, ref in line_refs}

    for df, pred in preds.items():
        outcome.predictions.append(pred)
        # Only fill missing fields, or upgrade a low-confidence unlabelled
        # heuristic hit (< 0.70) when our custom ML model is confident (>= 0.82).
        existing = result.get(df)
        if existing is not None and (
            existing.confidence >= 0.70
            or pred.confidence < 0.82
            or df is DF.BRAND_NAME
        ):
            continue
        if not _value_is_plausible(df, pred.value, pred.raw_text):
            # e.g. the label line "Net Weight:" retrieved without its number.
            continue
        ref = ref_by_text.get(pred.raw_text)
        norm_val = pred.value.lower()
        if df in (DF.RETAIL_SALE_PRICE, DF.UNIT_SALE_PRICE):
            m = re.search(r"(\d[\d,]*(?:\.\d{1,2})?)", pred.value)
            if m:
                norm_val = m.group(1).replace(",", "")
        result.fields[df] = FieldCandidate(
            value=pred.value,
            normalized_value=norm_val,
            confidence=round(min(0.92, pred.confidence), 3),
            source=ExtractionSource.ML_MODEL
            if hasattr(ExtractionSource, "ML_MODEL")
            else ExtractionSource.LLM_ASSIST,
            ref=ref,
            note=(
                f"Retrieved by {outcome.model_name} "
                f"(confidence {pred.confidence:.2f})."
            ),
        )
        outcome.filled_fields.append(df.value)

    # If the package declares an importer (and no manufacturer), an address
    # classified as MANUFACTURER_ADDRESS belongs to the importer.
    if (
        result.has(DF.IMPORTER_NAME)
        and not result.has(DF.MANUFACTURER_NAME)
        and not result.has(DF.IMPORTER_ADDRESS)
        and result.has(DF.MANUFACTURER_ADDRESS)
    ):
        addr = result.fields.pop(DF.MANUFACTURER_ADDRESS)
        result.fields[DF.IMPORTER_ADDRESS] = addr

    outcome.elapsed_ms = int((time.perf_counter() - started) * 1000)
    return outcome
