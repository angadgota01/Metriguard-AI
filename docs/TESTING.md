# Testing

```bash
env -u PYTHONPATH venv/bin/python -m pytest tests/ -v
```

**197 tests, all passing, ~20 seconds.**

Tests run against an isolated temporary SQLite database (`conftest.isolated_database`)
with `PROVIDER=none`, so they never touch working data and never make network calls.
The OCR engine is a session-scoped fixture because loading the ONNX models per test
would dominate the runtime.

## Coverage by module

| Module | Focus |
| --- | --- |
| `test_rule_engine.py` | Ruleset integrity, applicability, deterministic validation, fault isolation |
| `test_declaration_extraction.py` | All core fields, provenance, unit spellings, script detection |
| `test_mrp_detection.py` | Price formats, ambiguity handling, OCR digit repair |
| `test_ocr_extraction.py` | Real OCR, coordinate round-trip, quality metrics, evidence crops |
| `test_compliance_scoring.py` | Weights, verdicts, Rule 7 Table-I, font honesty |
| `test_report_generation.py` | PDF/DOCX validity, embedded evidence, archive |
| `test_end_to_end.py` | Acceptance workflow, five scenarios, robustness, LLM guards |
| `test_security.py` | bcrypt, RBAC, audit resilience |
| `test_pages.py` | All nine pages render; import-style regression guard |
| `test_dependencies.py` | Deployment dependency guards — OpenCV single-install, packages.txt, manifest drift |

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

## Manual verification

Automated tests cannot cover camera capture (needs a real device) or visual layout.
Before a demonstration, manually confirm:

- [ ] `python -m metriguard.api` starts and serves the client at http://127.0.0.1:8000
- [ ] Camera capture prompts for permission and adds a photo
- [ ] OCR evidence tab highlights the hovered line on the photograph
- [ ] A generated PDF opens and renders evidence images
- [ ] Restarting the app leaves the database intact (locally)
