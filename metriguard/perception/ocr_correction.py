"""Domain-aware OCR post-correction and text-plausibility gating.

Two problems this module solves
-------------------------------
1. **Statutory wording mangled by OCR.** The custom character model regularly
   produces readings like ``(inclusive ₹fall taxes)``, ``Net Quantiw`` or
   ``CountG ofodgin``. The deterministic extractor is strict, so a perfectly
   compliant label can fail a rule purely because of a two-character OCR slip.

   We repair this with a *noisy-channel lexicon corrector* restricted to the
   closed vocabulary of Legal Metrology declarations. A token is only rewritten
   when it is a near miss of a declaration keyword under a weighted edit
   distance in which known OCR confusions (``o↔₹``, ``l↔I↔|``, ``0↔o``,
   ``5↔s`` ...) are cheap. Brand names, addresses and numbers are never touched
   because they are not near any keyword, and digits are never rewritten.

2. **Garbage OCR presented as evidence.** On a blurred or low-resolution photo
   the OCR returns symbol soup. Every declaration then looks "absent" and the
   rule engine would raise a wall of false CRITICAL findings. The
   :func:`text_plausibility` score measures how much of the OCR output looks
   like real label text; the pipeline uses it as a *reliability gate* that
   turns would-be accusations into "inconclusive - re-photograph" outcomes.

The raw OCR reading is always preserved on the box (``raw_text``) so the
evidence chain can show exactly what was corrected and why.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

# --------------------------------------------------------------------------- #
# Closed vocabulary of declaration wording
# --------------------------------------------------------------------------- #
#: Words that appear in the statutory declarations of Indian packaged
#: commodities. Correction targets are restricted to this list.
LEXICON: frozenset[str] = frozenset(
    w.lower()
    for w in """
    net quantity qty weight wt volume vol contents content
    maximum retail price sale unit incl inclusive exclusive all taxes tax
    manufactured manufacturer marketed marketer packed packer imported importer
    distributed distributor by for on and the of from to at
    consumer customer care contact helpline email phone toll free number
    country origin made product products
    best before use date manufacture manufacturing packaging packing expiry
    month months year years within
    plot street road floor building unit industrial estate area sector phase
    district village nagar india
    private limited pvt ltd company
    generic name brand ingredients nutrition nutritional information
    storage store cool dry place
    synthetic demo label not real
    """.split()
)

#: Words too short for edit-distance matching but that matter in phrases.
_SHORT_WORDS = frozenset({"of", "by", "on", "to", "at", "all", "for", "and", "the", "use"})

#: Substitution costs for characters the custom OCR commonly confuses.
#: Unlisted substitutions cost 1.0.
#: Matching is case-insensitive, so every pair is stored lower-cased.
_CONFUSIONS: dict[frozenset, float] = {
    frozenset(p): 0.35
    for p in (
        "o0", "₹o", "₹0", "l1", "i1", "|l", "|i", "|1", "il", "ij",
        "s5", "a@", "uv", "cg", "ce", "do", "b8", "g9", "q9", "z2", "yv",
    )
}

#: Characters the OCR emits in place of letters inside words.
_LETTERISH = "₹0|1@5"

_RE_PVT = re.compile(r"\b(P[uUvVwWhH][tT1l]?|Pv1)\.?\s+(Ltd\.?|Limited)\b")

_TOKEN = re.compile(r"[A-Za-z₹0|1@5][A-Za-z₹0|1@5'’]*[A-Za-z₹0|1@5]|[A-Za-z]")


def _sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    return _CONFUSIONS.get(frozenset((a, b)), 1.0)


#: One glyph read in place of two (and vice versa): segmentation slips where
#: adjacent narrow letters are merged into a single connected component.
_SPLIT_CONFUSIONS: dict[tuple[str, str], float] = {
    ("w", "ty"): 0.5, ("d", "ri"): 0.5, ("d", "rt"): 0.5, ("h", "rt"): 0.5,
    ("d", "vt"): 0.5, ("m", "rn"): 0.4, ("m", "nn"): 0.5,
    ("g", "ry"): 0.6, ("n", "ri"): 0.5, ("u", "ii"): 0.5, ("h", "li"): 0.5,
    ("d", "cl"): 0.4, ("k", "lc"): 0.5, ("uu", "ct"): 0.6, ("w", "vv"): 0.3,
}


def weighted_distance(observed: str, target: str) -> float:
    """Weighted Levenshtein distance with OCR-confusion and split/merge costs."""
    observed, target = observed.lower(), target.lower()
    n, m = len(observed), len(target)
    inf = float("inf")
    d = [[inf] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = float(i)
    for j in range(m + 1):
        d[0][j] = float(j)
    for i in range(1, n + 1):
        oc = observed[i - 1]
        for j in range(1, m + 1):
            best = min(
                d[i - 1][j] + 1.0,                         # deletion
                d[i][j - 1] + 1.0,                         # insertion
                d[i - 1][j - 1] + _sub_cost(oc, target[j - 1]),
            )
            if j >= 2:                                     # one glyph -> two letters
                cost = _SPLIT_CONFUSIONS.get((oc, target[j - 2:j]))
                if cost is not None:
                    best = min(best, d[i - 1][j - 2] + cost)
            if i >= 2:                                     # two glyphs -> one letter
                cost = _SPLIT_CONFUSIONS.get((observed[i - 2:i], target[j - 1]))
                if cost is None:
                    cost = next(
                        (c for (a, b), c in _SPLIT_CONFUSIONS.items()
                         if b == observed[i - 2:i] and a == target[j - 1]), None,
                    )
                if cost is not None:
                    best = min(best, d[i - 2][j - 1] + cost)
            d[i][j] = best
    return d[n][m]


def _budget(length: int) -> float:
    """Maximum correction cost allowed for a token of this length.

    Short words only admit cheap *confusion* substitutions (never a free edit),
    otherwise ordinary words are rewritten into keywords: "Rice" -> "Price",
    "flour" -> "floor". Longer keywords tolerate one real edit plus confusions.
    """
    if length <= 3:
        return 0.4
    if length <= 5:
        return 0.75
    if length <= 8:
        return 1.5
    return 2.1


@lru_cache(maxsize=8192)
def _best_word(token: str) -> tuple[str, float] | None:
    """Nearest lexicon word within budget, or None."""
    low = token.lower()
    if low in LEXICON:
        return low, 0.0
    best: tuple[str, float] | None = None
    for word in LEXICON:
        if abs(len(word) - len(low)) > 2:
            continue
        if len(word) <= 3 and word not in _SHORT_WORDS:
            continue
        d = weighted_distance(low, word)
        if d <= _budget(len(word)) and (best is None or d < best[1]):
            best = (word, d)
    return best


@lru_cache(maxsize=8192)
def _best_split(token: str) -> tuple[list[str], float] | None:
    """Split a merged token (``ofall``, ``Consumercare``) into lexicon words."""
    low = token.lower()
    if len(low) < 4:
        return None
    best: tuple[list[str], float] | None = None
    for k in range(2, len(low) - 1):
        left, right = low[:k], low[k:]
        lw = _best_word(left)
        rw = _best_word(right)
        if not lw or not rw:
            continue
        cost = lw[1] + rw[1] + 0.25   # small penalty for inventing a space
        if cost <= _budget(len(low)) and (best is None or cost < best[1]):
            best = ([lw[0], rw[0]], cost)
    return best


def _match_case(original: str, word: str) -> str:
    letters = [c for c in original if c.isalpha()]
    if letters and all(c.isupper() for c in letters) and len(letters) > 1:
        return word.upper()
    if original[:1].isupper() or original[:1] in "|1":
        return word[:1].upper() + word[1:]
    return word


def _looks_numeric(token: str) -> bool:
    digits = sum(c.isdigit() for c in token)
    return digits >= max(1, len(token) // 2)


@dataclass
class Correction:
    original: str
    corrected: str
    cost: float


@dataclass
class CorrectedLine:
    text: str
    corrections: list[Correction] = field(default_factory=list)


_RE_MRP_SLIP = re.compile(r"\bM\.?\s?R\.?\s?P\.?\s*[T|]\b")
_RE_JUCEBY = re.compile(r"\b[JI]U[CS]E\s*BY\b", re.IGNORECASE)
_RE_IND_OF = re.compile(r"\bind\.?\s*of\b", re.IGNORECASE)
_RE_PRICE_USP_SLASH = re.compile(r"\b(\d+(?:\.\d{1,2})?)1\((\d+(?:\.\d{1,2})?)\)")
_RE_DATE_ONE_SLASH_R = re.compile(r"\b(\d{2})/(\d{2})1(\d{2,4})\b")
_RE_DATE_ONE_SLASH_L = re.compile(r"\b(\d{2})1(\d{2})/(\d{2,4})\b")
_RE_DATE_EIGHT_DIGIT = re.compile(r"\b(\d{2})1(\d{2})1(\d{2})\b")


def _repair_inkjet_slips(text: str) -> str:
    """Repair dot-matrix/inkjet slash-as-1 and MRP-rupee slips safely."""
    out = _RE_MRP_SLIP.sub("MRP ₹", text)
    out = _RE_JUCEBY.sub("USE BY", out)
    out = _RE_IND_OF.sub("incl. of", out)
    out = _RE_PRICE_USP_SLASH.sub(r"\1/(\2)", out)

    def _fix_slash(m: re.Match[str]) -> str:
        dd, mm, yy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        yr_ok = (20 <= yy <= 35) or (2020 <= yy <= 2035)
        if 1 <= dd <= 31 and 1 <= mm <= 12 and yr_ok:
            return f"{m.group(1)}/{m.group(2)}/{m.group(3)}"
        return m.group(0)

    out = _RE_DATE_ONE_SLASH_R.sub(_fix_slash, out)
    out = _RE_DATE_ONE_SLASH_L.sub(_fix_slash, out)
    out = _RE_DATE_EIGHT_DIGIT.sub(_fix_slash, out)
    return out


def correct_line(text: str) -> CorrectedLine:
    """Correct one OCR line. Numbers, prices and unknown words are preserved."""
    if not text:
        return CorrectedLine(text=text)

    # A rupee sign glued between letters is almost always an 'o' (P₹t -> Pot).
    # A rupee sign followed by a digit is a genuine price and is left alone.
    pre = re.sub(r"(?<=[A-Za-z])₹(?=[A-Za-z])", "o", text)
    pre = re.sub(r"(?<![\w])₹(?=[a-z]{2,})", "o", pre)
    # "Pvt Ltd" is routinely misread as "Pu Ltd", "PH Ltd" or "Pw Ltd"; the
    # tokens are too short for word-level matching, so repair the phrase.
    pre = _RE_PVT.sub(lambda m: "Pvt " + m.group(2), pre)
    pre = _repair_inkjet_slips(pre)

    corrections: list[Correction] = []
    out: list[str] = []
    pos = 0
    for m in _TOKEN.finditer(pre):
        token = m.group(0)
        out.append(pre[pos:m.start()])
        pos = m.end()

        if _looks_numeric(token) or "@" in token and "." in pre[m.end():m.end() + 6]:
            out.append(token)
            continue

        clean = token.strip("'’")
        replacement = None
        best = _best_word(clean)
        split = _best_split(clean) if (best is None or best[1] > 0) else None
        if split and (best is None or split[1] < best[1]):
            words = [_match_case(clean, split[0][0]), split[0][1]]
            replacement = (" ".join(words), split[1])
        elif best and best[1] > 0:
            replacement = (_match_case(clean, best[0]), best[1])

        if replacement and replacement[0] != token:
            corrections.append(Correction(token, replacement[0], round(replacement[1], 2)))
            out.append(replacement[0])
        else:
            out.append(token)
    out.append(pre[pos:])
    corrected = "".join(out)

    if pre != text and not corrections:
        corrections.append(Correction(text, corrected, 0.35))
    return CorrectedLine(text=corrected, corrections=corrections)


def correct_ocr_output(ocr) -> list[Correction]:
    """Correct every box of an :class:`OcrOutput` in place.

    Returns the list of corrections applied (for display in the UI).
    """
    applied: list[Correction] = []
    for box in ocr.boxes:
        result = correct_line(box.text)
        if result.text != box.text:
            if not getattr(box, "raw_text", ""):
                box.raw_text = box.text
            box.text = result.text
            applied.extend(result.corrections)
    ocr.corrections = applied
    return applied


# --------------------------------------------------------------------------- #
# Text plausibility (reliability gate)
# --------------------------------------------------------------------------- #
_VOWELS = set("aeiouyAEIOUY")
_RE_NUMERIC = re.compile(
    r"^[₹(]?\d[\d,]*(?:[.:/-]\d+)*[a-zA-Z%)]{0,4}[.,;:)]?$"
)
_RE_WORD = re.compile(r"^[(\"']?[A-Za-z][A-Za-z'’-]*[A-Za-z][.,;:)!?\"']{0,2}$")
_RE_EMAIL = re.compile(r"^[\w.+-]+@[\w-]+\.[\w.]+$")
_UNITS_SHORT = frozenset({"g", "kg", "mg", "ml", "l", "n", "no"})


def _single_token_quality(token: str) -> float:
    """Quality of an atomic (non-compound) token."""
    if _RE_EMAIL.match(token) or _RE_NUMERIC.match(token):
        return 1.0
    if token.lower().strip(".,;:()") in _UNITS_SHORT:
        return 1.0
    if _RE_WORD.match(token):
        letters = [c for c in token if c.isalpha()]
        vowels = sum(c in _VOWELS for c in letters)
        ratio = vowels / max(1, len(letters))
        if token.strip(".,;:()'\"").lower() in LEXICON:
            return 1.0
        if 0.15 <= ratio <= 0.75:
            # Mixed-case noise like "sYNTHETIc" still reads as a word.
            return 1.0 if len(letters) >= 3 else 0.6
        return 0.35
    if token in {"&", "-", "|", "/", ":", "₹", "Rs", "Rs."}:
        return 0.5
    return 0.0


def _token_quality(token: str) -> float:
    """1.0 for a token that looks like real label text, 0.0 for symbol soup."""
    q = _single_token_quality(token)
    if q > 0.0:
        return q
    # Valid compound tokens on Indian packaging often omit spaces around
    # hyphens, slashes, dots, colons or commas (e.g. "Energy-492kcal/[2]",
    # "Lic.No.10015043001129", "0.17/g", "Karnataka.E-mail:a@b.com").
    parts = [p for p in re.split(r"[-/,;:+*|()\[\].]+", token) if p]
    if len(parts) >= 2:
        total_len = sum(len(p) for p in parts)
        if total_len > 0:
            weighted = sum(len(p) * _single_token_quality(p) for p in parts) / total_len
            if weighted >= 0.6:
                return weighted
    return 0.0


def text_plausibility(lines: list[str]) -> float:
    """Share of OCR characters that belong to plausible tokens (0..1)."""
    total = good = 0.0
    for line in lines:
        for token in line.split():
            weight = len(token)
            total += weight
            good += weight * _token_quality(token)
    if total == 0:
        return 0.0
    return round(good / total, 3)
