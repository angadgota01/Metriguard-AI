# The AI pipeline

## Stage 1 — Perception

### Preprocessing (`perception/preprocessing.py`)

| Step | Detail | Why |
| --- | --- | --- |
| Resize | Longest side ≤ 1600 px, `INTER_AREA`, never upscales | Bounds inference time; upscaling adds no information |
| Skew estimate | Canny → probabilistic Hough → median angle of near-horizontal segments | Text baselines, not package borders |
| Deskew | Applied only when 0.7° ≤ \|skew\| ≤ 20°, canvas expanded | Below 0.7° rotation adds resampling blur for no gain; above 20° the estimate is more likely an artefact |
| CLAHE | On the L channel of LAB, clip 2.0, 8×8 tiles | Lifts local contrast on glossy packaging without blowing out already-bright regions the way global equalisation does |
| Denoise | Bilateral, d=5 | Edge-preserving — a Gaussian would soften glyph strokes |
| Sharpen | Unsharp mask (1.5 / −0.5, σ=1.6) | Recovers stroke edges softened by denoising |

The original array is copied on entry and never mutated.

### OCR (`perception/ocr_engine.py`)

**RapidOCR 3.9** running **PP-OCRv6** on **ONNX Runtime**.

Three models — detection (9.9 MB), angle classification (0.6 MB), recognition
(21.2 MB) — ship **inside the wheel**. There is no first-run download, which matters
because a cold container fetching model weights is a failure mode
waiting to happen.

Per region the engine returns text, confidence, a 4-point polygon and a character
height. Regions are sorted top-to-bottom then left-to-right into reading order.

**Character height is measured along the polygon's short edge**, not the axis-aligned
bounding box height. For rotated text the bbox overstates height considerably, which
would corrupt the Rule 7 estimate.

Measured on the demo labels: 0.2 s init, 0.3 s inference, mean confidence ≈ 0.99.

### Quality (`perception/quality.py`)

| Metric | Method |
| --- | --- |
| Sharpness | Variance of the Laplacian, normalised against 350 |
| Contrast | RMS contrast (σ of intensity), normalised against 60 |
| Brightness | Triangular score peaking at mid-grey (128) |
| Skew | Full marks to 2°, decaying to zero by 20° |
| Composite | 0.40 sharp + 0.30 contrast + 0.20 brightness + 0.10 skew |

Each metric maps to an actionable message ("hold the camera steady and refocus").

`region_contrast()` applies Otsu within a bounding box to separate ink from
substrate and returns a Michelson-style index — used by Rule 9(1)(b).

## Stage 2 — Interpretation

### Extraction (`interpretation/extractor.py`)

Two passes per field:

1. **Inline** — label and value in one OCR box: `"MRP Rs. 249.00"`
2. **Adjacent** — label in one box, value in the next 1–2 boxes: `"Net Quantity:"` / `"500 g"`

Confidence:

```
score = pattern_strength × (0.55 + 0.45 × ocr_confidence)
score × 0.88  if the match spanned adjacent boxes
```

Every candidate carries a `SourceRef` — image key, OCR index, bounding box and raw
text. **This provenance is what makes the evidence chain real.** Without it the UI
could only show text, not pixels.

Deliberate precedence rules:

- A labelled MRP always outranks a bare currency amount
- A unit sale price is excluded from MRP candidates (it is a separate declaration
  under Rule 6(11), not a competing price)
- A capture that looks like a date, a price, or is mostly non-alphabetic is rejected
  as an organisation name — this is what stops `"Mfg Date: 03/2026"` being read as a
  manufacturer

### Patterns (`interpretation/patterns.py`)

Tuned for Indian labels:

- Currency: `₹`, `Rs`, `Rs.`, `INR`, `rupees`
- Manufacture: `Mfd by`, `Mfg by`, `Manufactured by`, `Manf`, `MFD BY`, `Marketed by`
- Units: every common spelling of g/kg/ml/l/cm/m plus counts; non-standard units
  (oz, lb, fl oz) detected separately for Rule 6(1)(c)
- Phones: 1800-series toll-free, +91 mobiles, landlines with STD codes
- Numbers: Indian digit grouping (`1,20,000`), OCR confusions (`O`→`0`, `l`/`I`→`1`)
- Dates: `MM/YYYY`, `DD/MM/YYYY`, `MON YYYY`, bare year; 2-digit years expand
  70–99 → 1900s, else 2000s

Day defaults to 1 when only month and year are present — Rule 6(1)(d) requires only
month and year, so that is a *complete* declaration, not a deficient one.

### Classification (`interpretation/classifier.py`)

Weighted keyword evidence across 8 categories. Weights reflect discriminative power:
`fssai` scores 4.0, `oil` scores 1.5.

```
absolute   = min(1, top_score / 8)
margin     = (top − runner_up) / top
confidence = 0.55·absolute + 0.45·(absolute·margin) + 0.15·absolute
```

Below 0.35 the result is `UNKNOWN`, which routes category-dependent rules to human
review. A keyword model is used deliberately over a trained classifier: it is fully
auditable, an officer can be shown exactly which words drove the decision.

### Optional LLM assist (`interpretation/llm.py`)

Four hard constraints make hallucination structurally harmless:

1. **Gap-fill only** — may only populate fields left empty by the regex engine
2. **Confidence ceiling 0.80** — always below a labelled regex match (0.95)
3. **Grounding check** — the proposed value must appear in the OCR text under
   alphanumeric comparison, or it is discarded
4. **Silent degradation** — missing key, network error or malformed response all fall
   back to the regex result

The prompt instructs the model to transcribe only, explicitly forbids inference, and
explicitly forbids commenting on compliance. It is never asked whether a product is
compliant.

## Stage 3 — Vision

### Font analysis (`vision/font_analysis.py`)

Two modes, and the distinction is the system's central honesty guarantee:

**Uncalibrated** — report pixel height, state that physical size cannot be
determined, return `REQUIRES_FIELD_VERIFICATION`.

**Calibrated** — the inspector supplies a real package dimension:

```
mm_per_px = package_width_mm / image_width_px
height_mm = char_height_px × mm_per_px
```

compared against Rule 7 Table-I for the computed panel area — and labelled an
*automated estimate*, explicitly not a field-verified measurement.

Rule 7(3) width ratio is computed as mean glyph advance ÷ height, with `1`, `i`, `I`
and `l` exempted as the rule requires.

### Readability (`vision/readability.py`)

```
score = 0.35·ocr_confidence + 0.30·image_quality
      + 0.20·text_size + 0.15·detection_density
```

Every surface displaying it carries: *"This is a machine-generated indicator … not
itself a statutory legal measurement of legibility under Rule 9(1)(a)."*

## Performance

| Stage | Time |
| --- | --- |
| Engine init (once, cached) | ~0.2 s |
| Preprocessing | ~0.05 s |
| OCR (1600 px) | ~0.30 s |
| Extraction | <0.01 s |
| 22 rules | <0.01 s |
| **Total per image** | **~0.4 s** |
| Optional LLM assist | +1–3 s |

`st.cache_resource` holds the engine for the process lifetime — reloading 32 MB of
ONNX models per rerun would make the app unusable.
