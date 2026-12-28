# MetriGuard AI

### Automated Legal Metrology Compliance Inspector for Indian Packaged Commodities

> **Local deep learning reads the package. The deterministic rule engine checks it. Pixel-linked evidence explains every finding. The inspector decides.**

[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/ML-PyTorch%20CNN%20%2B%20scikit--learn-ee4c2c.svg)](metriguard/ml/)
[![FastAPI](https://img.shields.io/badge/api-FastAPI-123b63.svg)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/client-React%2019%20%2B%20TypeScript-123b63.svg)](web/)
[![Tests](https://img.shields.io/badge/tests-249%20passing-2F6F4E.svg)](#11-testing--field-benchmarking)
[![Licence](https://img.shields.io/badge/licence-MIT-informational.svg)](LICENSE)

---

## Table of contents

1. [Problem statement](#1-problem-statement)
2. [System overview & core principles](#2-system-overview--core-principles)
3. [Quick start](#3-quick-start)
4. [Full local setup & development](#4-full-local-setup--development)
5. [Using the web application](#5-using-the-web-application)
6. [Demonstration scenarios](#6-demonstration-scenarios)
7. [Photographing packages for inspection](#7-photographing-packages-for-inspection)
8. [AI, ML & compliance pipeline](#8-ai-ml--compliance-pipeline)
9. [Legal rule engine (LMPC Rules, 2011)](#9-legal-rule-engine-lmpc-rules-2011)
10. [The evidence chain](#10-the-evidence-chain)
11. [Testing & field benchmarking](#11-testing--field-benchmarking)
12. [Project structure](#12-project-structure)
13. [Technology stack](#13-technology-stack)
14. [Deployment](#14-deployment)
15. [Legal scope & disclaimer](#15-legal-scope--disclaimer)

---

## 1. Problem statement

Every pre-packaged commodity sold in India must display mandatory statutory declarations under the **Legal Metrology Act, 2009** and the **Legal Metrology (Packaged Commodities) Rules, 2011** — including manufacturer/packer/importer name and full postal address, common or generic name, net quantity in standard units, maximum retail price (MRP, inclusive of all taxes in Indian currency), unit sale price, month and year of manufacture/packing, best-before/use-by date for perishables, consumer care contact details, and country of origin for imported packages.

Enforcement relies heavily on manual physical inspection across retail shelves and online marketplaces. Missing declarations, illegible or low-contrast print, non-standard units, and package-versus-listing price discrepancies routinely go undetected.

---

## 2. System overview & core principles

MetriGuard AI is a full-stack compliance screening system built with **FastAPI**, **React 19 + TypeScript**, **PyTorch**, **OpenCV**, **RapidOCR (PP-OCRv6)**, and **scikit-learn**. It runs **completely offline by default** using locally executed computer vision and trained machine learning models.

| Design Principle | How It Is Enforced |
| --- | --- |
| **ML reads; deterministic rules decide** | Trained ML models handle optical character recognition and gap-fill field classification. Statutory compliance is decided exclusively by deterministic Python validators tied to versioned rule definitions. |
| **Local-first with cloud fallback** | All live web inspections run offline by default via `LocalHybridOcrEngine` (PP-OCRv6 + custom PyTorch `CharOCRCNN`) and `CustomFieldRetriever` (`TF-IDF + LogisticRegression`). When API keys are configured and local OCR fails or falls below `OCR_PLAUSIBILITY_MIN`, it automatically falls back to **Gemini → Groq**. |
| **No invented law** | All 22 rules live in [`metriguard/compliance/rules/lmpc_2011.json`](metriguard/compliance/rules/lmpc_2011.json) with `rule_id`, `legal_reference`, `requirement`, `source`, and `version`. |
| **Pixels are not millimetres** | Character heights are measured in **pixels** and converted to **millimetres** only when physical package dimensions are calibrated. Uncalibrated checks route to `REQUIRES_HUMAN_REVIEW`. |
| **Uncertainty is surfaced explicitly** | Low-readability or ambiguous regions trigger `REQUIRES_HUMAN_REVIEW` or `INCONCLUSIVE` rather than false non-compliance assertions. |
| **Pixel-level evidence chain** | Every finding stores a cropped bounding box from the **untouched original** photograph alongside OCR text, extracted value, legal basis, and officer review history. |

---

## 3. Quick start

Requires **Python 3.14** and **Node.js 20+**.

```bash
git clone https://github.com/angadgota01/Metriguard-AI.git
cd Metriguard-AI

pip install -r requirements.txt
pip install --no-deps -r requirements-extras.txt   # enables RapidOCR PP-OCRv6 ONNX runtime

# Build the React frontend once
cd web && npm install && npm run build && cd ..

# (Optional) Retrain custom ML models & export evaluation metrics
python3 -m metriguard.ml.train

# Start the unified FastAPI + React server
python3 -m metriguard.api
```

Open <http://127.0.0.1:8000>, sign in with a demonstration account (e.g. **Inspector**: `inspector` / `inspect123`), open **New inspection → Demo**, load **Missing mandatory declarations**, and click **Run analysis**.

---

## 4. Full local setup & development

### Prerequisites

- **Python 3.14** (`python3 --version`)
- **PyTorch (`torch`)** for `CharOCRCNN` training and inference (`metriguard/ml/char_ocr.py`)
- **Node.js 20+** for building the React client (`web/`)
- On slim Linux containers, install `libgl1` and `libglib2.0-0` (listed in `packages.txt`) for OpenCV.

### Environment configuration

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Default settings run locally with automatic **Gemini → Groq** fallback only when API keys are configured and local OCR fails or falls below `OCR_PLAUSIBILITY_MIN`:

```env
PROVIDER=custom_ml
MODEL=CustomML-FieldRetriever-v2
OCR_ENGINE=local
OCR_MIN_CONFIDENCE=0.50
OCR_MAX_SIDE_PX=2200
OCR_CORRECTION=true
OCR_PLAUSIBILITY_MIN=0.45
CLOUD_FALLBACK=true
GEMINI_API_KEY=
GROQ_API_KEY=
GROQ_MODEL=qwen/qwen3.8-27b
SEED_DEMO_DATA=true
```

Set `CLOUD_FALLBACK=false` to disable automatic fallback during local inspections, or `ENABLE_CLOUD_ENGINES=false` to hide Gemini and Groq from the API engine selector entirely.

### Frontend & API development mode

Run the FastAPI backend and Vite dev server side by side (Vite proxies `/api` to port `8000`):

```bash
python3 -m metriguard.api --reload   # Terminal 1 (API on :8000)
cd web && npm run dev                # Terminal 2 (UI on :5173)
```

On first startup, the server initializes `data/metriguard.db` (SQLite, 13 tables), seeds four role-based demonstration accounts, mirrors the JSON ruleset into the database, and runs the five synthetic demonstration scenarios through the live pipeline.

### Demonstration accounts

| Username | Password | Role | Permissions |
| --- | --- | --- | --- |
| `admin` | `admin123` | Administrator | Full access including user management and inspection deletion |
| `senior` | `senior123` | Senior Inspector | Create inspections, review/override findings, delete, audit trail |
| `inspector` | `inspect123` | Inspector | Create inspections, review findings, generate reports |
| `viewer` | `viewer123` | Viewer | Read-only access |

---

## 5. Using the web application

### 1. Capture or upload photographs (**New inspection**)

Up to **8 images** (JPG, PNG, WebP, BMP; max `10 MB` each, validated by magic-byte content sniffing) can be staged from:
- **Upload** — drag-and-drop or file picker
- **Camera** — live browser camera capture (requires localhost or HTTPS)
- **Demo** — five runtime-rendered synthetic compliance scenarios

Assign each image its panel category (`Front panel`, `Back panel`, `Side panel`, `MRP close-up`, `E-commerce listing`, etc.). Select the engine (`Local Hybrid ML` by default, which shows the active `Gemini -> Groq fallback` chain when API keys are configured; `RapidOCR PP-OCRv6` is always available, and `Gemini` / `Groq` appear as selectable fallback engines when keys are set), optionally supply physical package dimensions for Rule 7 calibration, and click **Run analysis**.

### 2. Inspect results (**Inspection detail**)

| Tab | Contents |
| --- | --- |
| **Summary** | Overall compliance score, 4-component score breakdown, product classification evidence, and per-image quality scores |
| **Findings** | Filterable rule evaluations (`All`, `Passed`, `Failed`, `For review`) with severity badges, expected vs detected values, recommended actions, and original-image evidence crops |
| **Declarations** | Structured extraction table showing all statutory fields, confidence scores, extraction sources (`REGEX`, `ML_MODEL`, `HEURISTIC`), and raw OCR provenance |
| **OCR evidence** | Interactive bounding-box overlay over the photograph comparing raw OCR readings with domain-repaired text |
| **Remediation** | Live what-if score simulator where ticking findings recalculates projected verdicts and drafts a compliant declaration block (PNG/TXT) |
| **Cross-source** | Side-by-side comparison of physical package declarations vs e-commerce listing screenshots (Rule 6(10) and Rule 18(1)) |
| **Reports** | One-click archival generation and download of **PDF** and editable **DOCX** inspection reports |

### 3. Officer review, analytics & administration

- **Findings review:** Inspectors confirm violations, dismiss false positives, refer items for field verification, or attach supporting field photographs. Every action is logged to an immutable audit trail.
- **Analytics & Risk targeting:** 90-day inspection trends, rule pass rates, severity heatmaps, and manufacturer/entity priority rankings driven by compliance gaps, repeat breaches, and recency.
- **Field benchmark & Rule repository:** Side-by-side evaluation metrics across real packaged-product photos and browsable statutory rule texts with JSON export.
- **Administration:** User management (`bcrypt` password hashing), role-permission matrix, and demo dataset seeding controls.

---

## 6. Demonstration scenarios

Each scenario generates synthetic label PNGs at runtime (marked `SYNTHETIC DEMO LABEL — NOT A REAL PRODUCT`) and runs through the exact same pipeline as real uploads:

| Scenario | Description | Expected Outcome |
| --- | --- | --- |
| **1. Compliant packaged food** | Rolled oats with all mandatory declarations and physical calibration dimensions | `COMPLIANT`, 0 failures |
| **2. Missing mandatory declarations** | Snack pack missing MRP, consumer care, manufacture date, and full address | `NON_COMPLIANT`, multiple CRITICAL/HIGH failures |
| **3. Readability / font size concern** | Small, low-contrast cosmetic label without physical calibration | `REVIEW_REQUIRED` — font/contrast escalated for verification |
| **4. Package vs e-commerce listing** | Coffee pack declaring MRP ₹549 / 250 g against an online listing at ₹599 / 200 g | `REVIEW_REQUIRED` / `NON_COMPLIANT` — Rule 6(10) & Rule 18(1) discrepancies |
| **5. Imported commodity** | Imported Swiss wafers with importer details and country of origin | `COMPLIANT`, conditional import rules evaluated |

---

## 7. Photographing packages for inspection

- **Capture priority:** (1) Front panel (for brand, generic name, and Rule 8(1) principal display panel checks), (2) Back/side declaration block, (3) MRP/coding-window close-up for small inkjet dates, (4) E-commerce listing screenshot when checking online consistency.
- **Best practices:** Lay the package flat in diffuse lighting without flash glare; shoot square-on (skew between `0.7°` and `20°` is auto-corrected); keep resolution at standard camera size (the pipeline preserves up to `2200 px` on the longest side).

---

## 8. AI, ML & compliance pipeline

```
UPLOAD / CAMERA
   ↓  (magic-byte validation & size check)
PREPROCESSING (perception/preprocessing.py)
   ├─ Resize ≤ 2200 px (never upscales)
   ├─ Hough-based deskew (0.7°–20°) with tracked inverse affine matrix
   └─ LAB CLAHE + bilateral denoise + unsharp mask
   ↓
OCR PERCEPTION (perception/ocr_engine.py + ml/char_ocr.py)
   ├─ LocalHybridOcrEngine (default):
   │    • PP-OCRv6 neural scene-text detector & recognizer (ONNX)
   │    • 90° CW/CCW orientation check on sparse/rotated front labels
   │    • PyTorch CharOCRCNN verification on low-confidence boxes
   │    • PyTorch CharOCRCNN '₹' glyph detection on MRP regions
   │    • Coding-window strip upscaling for faint inkjet MFD / USE BY dates
   │    • Automatic Gemini → Groq fallback (if keys set & local output fails / < OCR_PLAUSIBILITY_MIN)
   └─ Domain OCR repair & compound-token plausibility gating (ocr_correction.py)
   ↓
INTERPRETATION (interpretation/extractor.py + ml/field_retriever.py)
   ├─ Inline, 2D spatial column/row, shifted-table, and coding-pair extraction
   ├─ CustomFieldRetriever (char+word TF-IDF + LogisticRegression) gap-fill
   │    with strict per-field plausibility checks & verbatim grounding
   └─ Weighted keyword product classifier & e-commerce cross-source comparator
   ↓
COMPLIANCE & EVIDENCE (compliance/ + vision/)
   ├─ Applicability (MANDATORY / CONDITIONAL / NOT_APPLICABLE / REVIEW)
   ├─ 22 deterministic validators (validators.py)
   ├─ 4-component weighted score + severity penalty (scoring.py)
   └─ Pixel crops mapped back to the UNTOUCHED ORIGINAL photograph (annotate.py)
```

### Custom-trained ML models (`metriguard/ml/`)

Both models are trained and evaluated via [`metriguard/ml/train.py`](metriguard/ml/train.py), which writes weights and evaluation metrics (`training_metrics.json`, exposed at `GET /api/ml/metrics`):

1. **PyTorch Character OCR CNN (`CharOCRCNN` — [`char_ocr_cnn.pt`](metriguard/ml/models/char_ocr_cnn.pt))**
   - **Architecture:** 3-block 2D Convolutional Neural Network (`Conv2d(1→32→64→128)` with `BatchNorm2d`, `ReLU`, `MaxPool2d`, `AdaptiveAvgPool2d(2,2)`) concatenated with 2 geometric priors (`log(aspect_ratio)`, `fill_ratio`), followed by `Linear(514→192) → BatchNorm1d → ReLU → Dropout(0.20) → Linear(192→80)` (`254,192` parameters).
   - **Training Data:** `35,750` augmented `32×32` glyph patches (`31,460` train / `4,290` val) across `80` classes (`0–9`, `A–Z`, `a–z`, punctuation, and `₹`) rendered from `56` font/size variants with rotation (`±8°`), Gaussian blur, sensor noise, and morphological dilation/erosion.
   - **Metrics:** **86.46% validation accuracy** and **86.42% macro-F1** across 16 epochs on Apple Silicon MPS. In `LocalHybridOcrEngine`, it verifies uncertain regions and detects printed `₹` symbols missed by PP-OCRv6; in `CustomMlOcrEngine`, it powers standalone character-segmented OCR.

2. **Declaration Field & Value Retriever (`CustomFieldRetriever` — [`field_retriever.joblib`](metriguard/ml/models/field_retriever.joblib))**
   - **Architecture:** `FeatureUnion` combining character n-grams (`char_wb`, `2–5`, `25,000` features) and word n-grams (`1–3`, `12,000` features) with multinomial `LogisticRegression` (`C=8.0`), paired with prefix stripping and per-field plausibility validation.
   - **Training Data:** `16,259` raw synthetic, OCR-noisy, and dataset-enriched label lines deduplicated **before** splitting into `6,339` unique lines (`5,071` train / `1,268` val, **`0` verbatim train/val overlap**) across `16` classes (`15` statutory declaration fields + `NONE` hard negatives). Includes enriched `GENERIC_NAME` and `IMPORT_DATE` examples, varied Indian industrial addresses, and randomized nutrition/FSSAI/batch/barcode/allergen hard negatives.
   - **Metrics:** **99.61% validation accuracy** and **99.66% macro-F1** on the deduplicated 20% stratified split (**86.75% accuracy / 84.38% macro-F1** on an 83-line out-of-distribution benchmark).

Retrain both models and regenerate [`training_metrics.json`](metriguard/ml/models/training_metrics.json), or retrain only the field retriever (preserving `char_ocr_cnn.pt` and its existing metrics):

```bash
python3 -m metriguard.ml.train
python3 -m metriguard.ml.train --field-only
```

### Reliability & partial-illegibility guards

- **Reliability gate:** If overall OCR text plausibility falls below `OCR_PLAUSIBILITY_MIN` (`0.45`), no non-compliance failure is asserted — failures become `REQUIRES_HUMAN_REVIEW` and the verdict is `INCONCLUSIVE`.
- **Partial illegibility:** If `≥ 15%` of a package image's multi-character lines are unreadable, failed checks are escalated to `REQUIRES_HUMAN_REVIEW` with an explicit warning.

### Compliance scoring

`Overall = 0.40 × Completeness + 0.25 × Content + 0.20 × Readability + 0.15 × Consistency − Severity Penalty`

- `PASS` = full credit, `REQUIRES_HUMAN_REVIEW` = 50% credit, `FAIL` = 0, `NOT_APPLICABLE` = excluded.
- `NON_COMPLIANT` is issued conservatively when `Overall ≤ 50.0` **and** there is at least one `CRITICAL` failure or at least two `HIGH`-or-worse failures.

---

## 9. Legal rule engine (LMPC Rules, 2011)

All **22 rules** are defined in [`metriguard/compliance/rules/lmpc_2011.json`](metriguard/compliance/rules/lmpc_2011.json) and mapped 1-to-1 to deterministic functions in [`metriguard/compliance/validators.py`](metriguard/compliance/validators.py):

| Rule ID | Legal Reference | Requirement | Severity |
| --- | --- | --- | --- |
| `LM-PC-001` | Rule 6(1)(a) | Manufacturer / packer name and address | CRITICAL |
| `LM-PC-002` | Rule 6(1)(a), 10(1) | Importer name and address *(imports)* | CRITICAL |
| `LM-PC-003` | Rule 6(1)(aa) | Country of origin *(imports)* | HIGH |
| `LM-PC-004` | Rule 6(1)(b) | Common or generic name of commodity | HIGH |
| `LM-PC-005` | Rule 6(1)(c) | Net quantity declaration | CRITICAL |
| `LM-PC-006` | Rule 6(1)(c) | Net quantity in standard units | MEDIUM |
| `LM-PC-007` | Rule 6(1)(d) | Month and year of manufacture / packing | HIGH |
| `LM-PC-008` | Rule 6(1)(da) | Best before / use by *(perishables)* | HIGH |
| `LM-PC-009` | Rule 6(1)(e) | Retail sale price (MRP) | CRITICAL |
| `LM-PC-010` | Rule 6(1)(e) | MRP declared inclusive of all taxes | MEDIUM |
| `LM-PC-011` | Rule 6(1)(e) | MRP expressed in Indian currency | MEDIUM |
| `LM-PC-012` | Rule 6(1)(e), 18(2) | Single unambiguous MRP | HIGH |
| `LM-PC-013` | Rule 6(2) | Consumer care details (phone, email, address) | HIGH |
| `LM-PC-014` | Rule 6(11) | Unit sale price declaration | LOW |
| `LM-PC-015` | Rule 7(2) + Table-I | Minimum character height (calibrated mm or uncalibrated review) | MEDIUM |
| `LM-PC-016` | Rule 7(3) | Character width ≥ ⅓ of height | LOW |
| `LM-PC-017` | Rule 9(1)(a) | Legible and prominent declaration | MEDIUM |
| `LM-PC-018` | Rule 9(1)(b) | Contrasting colour for price/quantity | MEDIUM |
| `LM-PC-019` | Rule 9(4) | Hindi or English script | LOW |
| `LM-PC-020` | Rule 8(1) | Declarations on principal display panel | LOW |
| `LM-PC-021` | Rule 6(10) | Mandatory declarations on e-commerce listings | HIGH |
| `LM-PC-022` | Rule 6(10), 18(1) | Package/listing consistency; no sale above MRP | HIGH |

**Source text:** [`legal/LMPC_Rules_2011_source_text.txt`](legal/LMPC_Rules_2011_source_text.txt).

---

## 10. The evidence chain

Every non-passing check maintains an auditable link:

1. **Untouched original photograph** stored as a database BLOB (never the preprocessed derivative)
2. **Padded evidence crop** mapped back via the inverted affine transform (`polygon_to_original_bbox`)
3. **Raw & repaired OCR text** with confidence score
4. **Extracted declaration** and provenance (`REGEX`, `ML_MODEL`, `HEURISTIC`)
5. **Versioned legal rule** and validation rationale
6. **Inspector review decision(s)** and optional field attachments

When a mandatory declaration is absent, the full examined panel is attached so nothing is fabricated.

---

## 11. Testing & field benchmarking

### Automated tests

Run the full test suite (**249 tests passing** covering rules, extraction, MRP detection, coordinate round-trips, custom PyTorch CNN & deduplicated field retriever, Gemini → Groq fallback, reporting, security, and API workflows):

```bash
python -m pytest tests/ -v
```

### Model validation & held-out test results

All metrics below are from verified held-out validation splits, cross-font / out-of-distribution (OOD) test sets, and the 200-image real-world Open Food Facts India benchmark (machine-readable training metrics are also exported to [`metriguard/ml/models/training_metrics.json`](metriguard/ml/models/training_metrics.json) and served at `GET /api/ml/metrics`).

#### Validation & test datasets used

1. **Synthetic Multi-Font Glyph Validation & Test Datasets (`CharOCRCNN`):**
   - *Training 12% stratified split:* `35,750` augmented `32×32` binary glyph masks (`31,460` train / `4,290` val) across `80` classes rendered in memory by `metriguard/ml/train.py` from 56 font/size variants (7 fonts × 8 sizes with ±8° rotation, Gaussian blur, sensor noise, dilate/erode).
   - *In-distribution held-out glyph test:* `6,396` freshly rendered glyphs across 5 matching training font families on Windows (`arial.ttf`, `arialbd.ttf`, `verdana.ttf`, `trebuc.ttf`, `cour.ttf`, sizes 14/21/30/36, clean + 3× augmented, seed 2026).
   - *Cross-font held-out glyph test:* `8,949` freshly rendered glyphs across 7 Windows fonts including 4 unseen fonts (`times.ttf`, `calibri.ttf`, `georgia.ttf`, `consola.ttf` plus `arial.ttf`, `arialbd.ttf`, `verdana.ttf`, clean + 3× augmented, seed 999).
2. **Deduplicated Indian Commodity Label-Line Validation Split (`CustomFieldRetriever`):** `16,259` raw lines combining Indian LMPC declaration templates, OCR-noise variants, hard `NONE` negatives, and real product/brand/quantity metadata from Open Food Facts India (`annotations.json` & `back_annotations.json`), deduplicated to `6,339` unique lines before 80/20 stratified split (`5,071` train / `1,268` held-out val, **0 verbatim overlap**).
3. **Out-of-Distribution (OOD) Unseen Indian Label-Line Test Set (`CustomFieldRetriever`):** `83` hand-curated unseen packaging lines spanning all 16 classes (unseen Indian brands/manufacturers/PIN-coded addresses, alternate abbreviations like `DOM`, `DOI`, `USP`, `BB`, noisy OCR glitches, multi-field single lines, and 14 hard `NONE` distractors such as nutrition rows, FSSAI numbers, allergens, batch codes, and barcodes).
4. **Real-World Open Food Facts India Packaging Dataset (End-to-End Field Benchmark & Real OCR Check):** `200` full-resolution real photographs of Indian retail products downloaded from Open Food Facts (`100` front/packaging via `import_json_front.py` + `100` back-of-pack via `import_json_back.py`, covering `73` brands and `143` products with crowd-sourced ground-truth net quantity; saved locally under `legal_metrology_dataset/`).
5. **Synthetic Compliance Demo Scenarios:** `5` runtime-rendered Indian commodity label & e-commerce listing scenarios in `metriguard/demo/generator.py` exercising all 22 LMPC Rules 2011 checks.

#### Summary across held-out validation & test sets

| Model | Evaluation Set | Size | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`CharOCRCNN`** (`char_ocr_cnn.pt`, 80 classes) | In-distribution held-out glyph test (5 matching training fonts, clean + 3× aug) | 6,396 glyphs | **88.24%** | **88.46%** | **88.24%** | **88.17%** | **88.17%** |
| **`CharOCRCNN`** | Cross-font held-out test (7 Windows fonts incl. 4 unseen, clean + 3× aug) | 8,949 glyphs | **85.02%** | **85.63%** | **85.02%** | **85.01%** | **85.02%** |
| **`CustomFieldRetriever`** (`field_retriever.joblib`, 16 classes) | Deduplicated 20% held-out validation split (**0 verbatim overlap**) | 1,268 lines (5,071 train) | **99.61%** | **99.62%** | **99.70%** | **99.66%** | **99.61%** |
| **`CustomFieldRetriever`** | Out-of-distribution (OOD) unseen Indian label-line test | 83 lines (all 16 classes) | **86.75%** (72/83) | **91.00%** | **84.00%** | **84.38%** | **86.75%** |

*Note:* The original training-run 12% stratified validation split saved in [`training_metrics.json`](metriguard/ml/models/training_metrics.json) (`4,290` val / `31,460` train on macOS fonts) recorded **86.46%** Accuracy, **86.42%** Macro-F1, and **86.46%** Weighted-F1 (macro precision/recall were not logged by that earlier training script).

#### `CharOCRCNN` cross-font held-out accuracy (clean vs. augmented)

| Font | Category | Clean Accuracy | Augmented Accuracy |
| --- | --- | --- | --- |
| `arial.ttf` | In-distribution sans | 92.16% | 84.98% |
| `arialbd.ttf` | In-distribution bold | 93.12% | 86.34% |
| `verdana.ttf` | In-distribution wide | 92.81% | 86.65% |
| `consola.ttf` | Unseen monospace | 92.50% | 81.33% |
| `georgia.ttf` | Unseen serif | 90.00% | 81.32% |
| `calibri.ttf` | Unseen sans | 89.06% | 80.92% |
| `times.ttf` | Unseen serif | 87.77% | 79.44% |

#### `CustomFieldRetriever` OOD per-class breakdown (83 unseen lines)

| Class | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| `COUNTRY_OF_ORIGIN` | 1.00 | 1.00 | **1.00** | 4 |
| `MANUFACTURER_ADDRESS` | 1.00 | 1.00 | **1.00** | 5 |
| `PACKER_NAME` | 1.00 | 1.00 | **1.00** | 3 |
| `UNIT_SALE_PRICE` | 1.00 | 1.00 | **1.00** | 4 |
| `NET_QUANTITY` | 1.00 | 0.88 | **0.93** | 8 |
| `RETAIL_SALE_PRICE` | 1.00 | 0.88 | **0.93** | 8 |
| `BEST_BEFORE` | 1.00 | 0.83 | **0.91** | 6 |
| `CONSUMER_CARE` | 1.00 | 0.80 | **0.89** | 5 |
| `GENERIC_NAME` | 0.80 | 1.00 | **0.89** | 4 |
| `NONE` | 0.74 | 1.00 | **0.85** | 14 |
| `MANUFACTURE_DATE` | 0.83 | 0.83 | **0.83** | 6 |
| `PACKING_DATE` | 1.00 | 0.67 | **0.80** | 3 |
| `MANUFACTURER_NAME` | 0.80 | 0.67 | **0.73** | 6 |
| `BRAND_NAME` | 1.00 | 0.50 | **0.67** | 2 |
| `IMPORT_DATE` | 0.40 | 1.00 | **0.57** | 2 |
| `IMPORTER_NAME` | 1.00 | 0.33 | **0.50** | 3 |

*Real-world sanity check on `570` RapidOCR lines from `30` Open Food Facts India back-of-pack photos:* **0 `BRAND_NAME` false positives** (reduced from 116 before upgrading from `main`), with **29** plausible declarations accepted (`GENERIC_NAME`: 10 — including 4 genuine product names and 6 ingredient/OCR fragments; `MANUFACTURER_ADDRESS`: 6; `MANUFACTURER_NAME`: 5; `CONSUMER_CARE`: 5; `RETAIL_SALE_PRICE`: 1; `UNIT_SALE_PRICE`: 1; `COUNTRY_OF_ORIGIN`: 1).

#### Synthetic demo scenarios

All 5 built-in scenarios matched verdicts (**5/5**) across `local`, `rapidocr`, and standalone `custom` CNN (`COMPLIANT` on Demos 1 & 5, `NON_COMPLIANT` on Demo 2, `REVIEW_REQUIRED` on Demos 3 & 4).

### Real-product dataset & field benchmark

Download real Indian packaged-product photos from Open Food Facts and benchmark local engines:

```bash
python3 import_json_front.py
python3 import_json_back.py
python3 scripts/run_benchmark.py --engine local --engine custom --engine rapidocr
```

Verified benchmark across **200 real Indian packaged-product photos** (100 front, 100 back, 73 brands, 143 with ground-truth net quantity):

| Engine | Readable % | Mean Plausibility | Brand Recall | Net Qty Accuracy | Gate Tripped % | Median Latency |
| --- | --- | --- | --- | --- | --- | --- |
| **`local` (PP-OCRv6 + PyTorch CNN)** | **98.0%** | **91.2%** | 46.6% | **7.7%** | **2.0%** | 3,284 ms |
| `rapidocr` (PP-OCRv6 standalone) | 97.0% | 86.8% | **47.7%** | **7.7%** | 3.0% | **1,753 ms** |
| `custom` (standalone PyTorch CNN) | 1.0% | 9.9% | 4.7% | 4.2% | 99.0% | 5,644 ms |

**Front vs. back panel breakdown (`local` Hybrid):**
- **Front panel (n=100):** 99.0% readable, 92.3% mean plausibility, 61.9% brand recall, 6.9% net-qty accuracy.
- **Back panel (n=100):** 97.0% readable, 90.0% mean plausibility, 31.2% brand recall, 8.5% net-qty accuracy.

*Note:* Standalone `custom` CNN still gates `INCONCLUSIVE` on 99.0% of real photos because classical OpenCV connected-component segmentation breaks on curved/glossy/cluttered packaging. `LocalHybridOcrEngine` resolves this by pairing PP-OCRv6 scene-text detection with `CharOCRCNN` verification and `₹` glyph detection. Results are cached under `data/benchmark/` and displayed on the in-app **Field benchmark** page.

---

## 12. Project structure

```
Metriguard-AI/
├── requirements.txt                # Core web, ML, vision, DB, reporting dependencies
├── requirements-extras.txt         # RapidOCR + ONNX Runtime (--no-deps)
├── packages.txt                    # Linux system libs (libgl1, libglib2.0-0)
├── .env.example                    # Environment configuration template
├── pytest.ini
├── import_json_front.py            # Open Food Facts front-panel dataset importer
├── import_json_back.py             # Open Food Facts back-panel dataset importer
│
├── metriguard/
│   ├── pipeline.py                 # End-to-end orchestration + DB persistence
│   ├── api/                        # FastAPI app, session auth, routes, engine cache
│   ├── ml/
│   │   ├── char_features.py        # 32x32 CNN glyph patches + 626-d MLP features
│   │   ├── char_ocr.py             # CharOCRCNN (PyTorch) & CustomMlOcrEngine
│   │   ├── field_retriever.py      # CustomFieldRetriever + plausibility guards
│   │   ├── train.py                # Dataset generator, trainer, metrics exporter
│   │   └── models/                 # char_ocr_cnn.pt, field_retriever.joblib, training_metrics.json
│   ├── perception/
│   │   ├── preprocessing.py        # Resize, deskew, LAB CLAHE, unsharp + inverse transform
│   │   ├── ocr_engine.py           # LocalHybridOcrEngine, CustomMlOcrEngine, RapidOcrEngine
│   │   ├── ocr_correction.py       # Domain-lexicon repair, inkjet fixes, text_plausibility
│   │   ├── quality.py              # Sharpness, contrast, brightness, skew metrics
│   │   └── gemini_engine.py        # Automatic Gemini → Groq cloud vision fallback (when API keys are set)
│   ├── interpretation/
│   │   ├── patterns.py             # Indian label regexes (MRP, USP, dates, units, phones)
│   │   ├── extractor.py            # 2D spatial, shifted-column & coding-pair extraction
│   │   ├── classifier.py           # Weighted product category & import classifier
│   │   ├── ecommerce.py            # E-commerce listing parser & cross-source diff
│   │   └── llm.py                  # Grounded field-retrieval assist adapter
│   ├── compliance/
│   │   ├── rules/lmpc_2011.json    # Versioned 22-rule LMPC 2011 repository
│   │   ├── applicability.py        # Rule applicability evaluation
│   │   ├── validators.py           # 22 deterministic rule validators
│   │   ├── engine.py               # Rule loader, evaluator & DB mirror
│   │   ├── scoring.py              # 4-component weighted score + severity penalty
│   │   ├── remediation.py          # What-if simulator & compliant block drafter
│   │   └── risk.py                 # Entity risk ranking
│   ├── vision/                     # Rule 7 Table-I font check, readability, evidence crops
│   ├── dataset/                    # Open Food Facts loader & incremental benchmark
│   ├── reporting/                  # PDF (ReportLab) and DOCX (python-docx) generators
│   ├── demo/                       # Runtime synthetic label generator & DB seeder
│   └── core/                       # Config, enums, SQLAlchemy models, repository, bcrypt/RBAC
│
├── web/                            # React 19 + TypeScript + Tailwind CSS client (Vite)
├── scripts/                        # Benchmark runner & EL report generator
├── legal/                          # Official LMPC Rules 2011 text extract
├── docs/                           # Detailed module documentation
└── tests/                          # Automated test suite
```

---

## 13. Technology stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| **Backend & API** | Python 3.14, FastAPI, Uvicorn | REST API, signed cookie sessions, OpenAPI docs, SPA serving |
| **Frontend** | React 19, TypeScript, Vite, Tailwind CSS, TanStack Query, Recharts | Inspection workflow, OCR overlay, remediation simulator, analytics |
| **Local OCR & Deep Learning** | PyTorch (`CharOCRCNN`), RapidOCR (PP-OCRv6 ONNX), OpenCV | Hybrid scene-text detection, low-confidence verification, `₹` glyph detection, coding-window recovery |
| **Field Retrieval ML** | scikit-learn (`FeatureUnion` TF-IDF + `LogisticRegression`) | Statutory declaration classification and gap-fill extraction |
| **Persistence** | SQLAlchemy 2.0 + SQLite (PostgreSQL-portable) | 13 relational tables with BLOB image storage |
| **Reporting & Auth** | ReportLab, `python-docx`, `bcrypt` | Archival PDF/DOCX reports and salted RBAC authentication |

---

## 14. Deployment

The compiled React bundle (`web/dist/`) is served directly by FastAPI, so production runs as a single process:

```bash
pip install -r requirements.txt
pip install --no-deps -r requirements-extras.txt
(cd web && npm ci && npm run build)
python3 -m metriguard.api --host 0.0.0.0 --port 8000
```

Set `DATABASE_URL` to a managed PostgreSQL instance and `SESSION_SECRET` to a persistent random secret for multi-deploy persistence, and terminate TLS at a reverse proxy so camera capture and `https_only` session cookies work properly.

---

## 15. Legal scope & disclaimer

> **This system performs automated screening only and does not make legal determinations.**
>
> Findings support, and do not replace, inspection by an authorised officer under the Legal Metrology Act, 2009 and the Legal Metrology (Packaged Commodities) Rules, 2011. Physical dimensions, principal display panel placement, and printed colour contrast cannot be definitively verified from an uncalibrated photograph and are escalated for field verification.
>
> **The Legal Metrology Act, 2009 and the Rules made under it, as published in the Gazette of India, prevail in case of any discrepancy.**
