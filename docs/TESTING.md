# Testing

```bash
python -m pytest tests/ -v
```

**249 tests, all passing.**

Tests run against an isolated temporary SQLite database (`conftest.isolated_database`)
with `PROVIDER=none`, so they never touch working data and never make network calls.
The OCR engine is a session-scoped fixture because loading the ONNX models per test
would dominate the runtime.

## Coverage by module

| Module | Focus |
| --- | --- |
| `test_api.py` | REST API auth, RBAC, meta engine exposure (incl. Gemini/Groq fallback), workflow, discard/reseed |
| `test_compliance_scoring.py` | Weights, verdicts, Rule 7 Table-I, font honesty |
| `test_custom_ml.py` | `CharOCRCNN`, `LocalHybridOcrEngine`, deduplicated `CustomFieldRetriever` (zero verbatim overlap, `GENERIC_NAME` & `IMPORT_DATE`) |
| `test_declaration_extraction.py` | All core fields, provenance, unit spellings, script detection |
| `test_dependencies.py` | Deployment dependency guards — OpenCV single-install, packages.txt, manifest drift |
| `test_end_to_end.py` | Acceptance workflow, five scenarios, robustness, LLM guards |
| `test_gemini_engine.py` | Gemini/Groq vision grounding, box parsing, `LocalHybridOcrEngine` automatic fallback chain |
| `test_innovations.py` | Domain OCR repair, reliability gate, remediation simulator, risk targeting, dataset helpers |
| `test_mrp_detection.py` | Price formats, ambiguity handling, OCR digit repair |
| `test_ocr_extraction.py` | Real OCR, coordinate round-trip, quality metrics, evidence crops |
| `test_report_generation.py` | PDF/DOCX validity, embedded evidence, archive |
| `test_rule_engine.py` | Ruleset integrity, applicability, deterministic validation, fault isolation |
| `test_security.py` | bcrypt, RBAC, audit resilience |

## Tests that encode product guarantees

These are not coverage padding — each one locks in a promise the system makes.

**`test_uncalibrated_font_check_refuses_to_claim_millimetres`**
A photograph has no scale. Without calibration the font check must return
`REQUIRES_HUMAN_REVIEW` and say so in words. If this test ever fails, the system has
started fabricating physical measurements.

**`test_llm_assist_rejects_values_absent_from_the_ocr_text`**
The anti-hallucination guard. A model proposing "Entirely Invented Foods Pvt Ltd"
must have it discarded because the string is not in the OCR text.

**`test_llm_assist_never_overwrites_deterministic_extraction`**
Regex evidence always wins over a model's opinion.

**`test_coordinates_map_back_to_the_original_after_deskew`**
After a 5° rotation, every OCR polygon must still map back inside the original image
bounds — otherwise evidence crops would show the wrong pixels.

**`test_a_broken_rule_does_not_abort_the_inspection`**
Monkeypatches a validator to raise. Every other rule must still evaluate, and the
broken one becomes a review item rather than vanishing.

**`test_full_inspection_workflow`** (`test_api.py`)
Drives the REST endpoints the web client uses: upload a scenario, read the detail,
fetch images, simulate remediation, record a decision, confirm the record can no
longer be discarded, and download a generated PDF.

**`test_exactly_one_opencv_distribution_is_pinned`**
`rapidocr` hard-depends on the full `opencv_python`. Pinning
`opencv-python-headless` as well installed two dists into the same `cv2/` directory,
and when the full build won the deployed app died with
`ImportError: libGL.so.1`. This test, plus `test_packages_txt_supplies_opencv_system_libraries`,
prevents that regression.

**`test_ambiguous_mrp_goes_to_review_not_to_failure`**
Multiple prices may be a revised or promotional price. The system must ask, not
accuse.

**`test_a_lone_low_severity_failure_does_not_read_as_non_compliant`**
Protects the credibility of the headline verdict.

**`test_unknown_user_is_rejected_indistinguishably`**
Sign-in failure must not reveal whether a username exists.

## Acceptance workflow test

`test_full_workflow_upload_to_report` walks the entire brief in one test:

```
UPLOAD → validation → OCR → EXTRACTION → RULE ENGINE → VIOLATION
       → EVIDENCE → REVIEW → REPORT (PDF + DOCX) → DASHBOARD
```

It asserts that every violation has attached evidence with actual image bytes, that a
review decision changes status and is recorded, and that both report formats are
structurally valid.

## Model validation & held-out evaluation

See Section 11 of [README.md](../README.md#11-testing--field-benchmarking) for full per-font and per-class tables and dataset descriptions. Summary:

| Model | Evaluation Set | Size | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`CharOCRCNN`** (`char_ocr_cnn.pt`, 80 classes) | In-distribution held-out glyph test (5 matching fonts, clean + 3× aug) | 6,396 glyphs | **88.24%** | **88.46%** | **88.24%** | **88.17%** | **88.17%** |
| **`CharOCRCNN`** | Cross-font held-out test (7 Windows fonts incl. 4 unseen, clean + 3× aug) | 8,949 glyphs | **85.02%** | **85.63%** | **85.02%** | **85.01%** | **85.02%** |
| **`CustomFieldRetriever`** (`field_retriever.joblib`, 16 classes) | Deduplicated 20% held-out validation split (**0 verbatim overlap**) | 1,268 lines (5,071 train) | **99.61%** | **99.62%** | **99.70%** | **99.66%** | **99.61%** |
| **`CustomFieldRetriever`** | Out-of-distribution (OOD) unseen Indian label-line test | 83 lines (all 16 classes) | **86.75%** (72/83) | **91.00%** | **84.00%** | **84.38%** | **86.75%** |

On the **200-image real-world Open Food Facts India field benchmark** (100 front, 100 back), `local` (`LocalHybridOcrEngine`: PP-OCRv6 + PyTorch `CharOCRCNN`) achieved **98.0% readable**, **91.2% mean plausibility**, **46.6% brand recall**, **7.7% net-qty accuracy**, and **2.0% gate tripped** (median 3,284 ms), compared to standalone `rapidocr` (97.0% readable, 86.8% plausibility, 47.7% brand recall, 1,753 ms) and standalone `custom` CNN (1.0% readable, 9.9% plausibility, 99.0% gate tripped, 5,644 ms).

## Manual verification

Automated tests cannot cover camera capture (needs a real device) or visual layout.
Before a demonstration, manually confirm:

- [ ] `python -m metriguard.api` starts and serves the client at http://127.0.0.1:8000
- [ ] Camera capture prompts for permission and adds a photo
- [ ] OCR evidence tab highlights the hovered line on the photograph
- [ ] A generated PDF opens and renders evidence images
- [ ] Restarting the app leaves the database intact (locally)
