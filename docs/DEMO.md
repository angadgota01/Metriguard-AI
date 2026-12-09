# Demonstration guide

## Before you start

1. **Start the app** with `python -m metriguard.api` (or `start.bat`) and open
   http://127.0.0.1:8000. The first analysis loads the OCR model; run one before presenting.
2. **Sign in as `inspector` / `inspect123`** — the role that shows the full workflow.
3. Confirm the dashboard is populated (it seeds automatically on first run).

## The 5-minute script

### 1. Dashboard (30 s)
> "Every number here is computed from the database — inspections, findings by
> severity, rule pass rates. Nothing is hard-coded."

Point at **Rule performance** — the requirements the market fails most often.

### 2. Live analysis (90 s)
**New inspection → Demo scenarios → Demo 2 → Load → Run analysis**

Narrate while it runs: *"preprocessing, OCR, declaration extraction, classification,
applicability, 22 rules, scoring — about half a second."*

Result: `NON-COMPLIANT`, 5 failures including 2 CRITICAL.

### 3. The evidence chain (60 s) — **the centrepiece**
Open the **OCR evidence** tab. Hover a recognised line to highlight its box on the photograph.

> "The box highlights on the image, and the finding carries a crop from the **original**
> photograph — not the processed one. This text produced that declaration. This is
> the link between pixels and law."

Then **Findings** — open a CRITICAL finding and walk: requirement → what was
detected → basis → evidence crop → recommended action → confidence.

### 4. The trust moment (45 s) — **do not skip this**
Load **Demo 3** and analyse. Open the font-size finding.

> "It says: *estimated character height 14 pixels; physical size cannot be reliably
> determined from this image; field verification required.*
>
> A photograph has no scale. The system could have multiplied by a guess and called
> it a violation. It refuses. **That refusal is what makes the rest trustworthy.**"

Then load **Demo 1**, which supplies real package dimensions, and show Rule 7 Table-I
resolving to a 2.5 mm requirement and passing — explicitly labelled an *estimate*.

### 5. Cross-source (45 s)
**Demo 4 → Run analysis → Cross-source tab**

> "Package declares ₹549 for 250 g. The listing sells at ₹599 for 200 g. Rule 6(10)
> requires the listing to carry the declarations; Rule 18(1) prohibits sale above the
> declared MRP."

### 6. Human review (30 s)
**Findings review** → select a finding → **Confirm violation** with a comment.

> "AI flags. The inspector decides. Recorded with reviewer, timestamp and reason, and
> written to the audit log."

### 7. Report (40 s)
**Reports → Generate PDF** → download and open.

Show the verdict banner, the rule-by-rule table, an embedded evidence crop, the
signature block and the legal disclaimer.

### 8. Close (20 s)
Back to the **Dashboard** — it has updated.

> "AI reads the package. The rule engine checks it. Evidence explains the finding.
> The inspector decides. The system writes the report."

## Demonstrating with a real product

If you have a physical package to hand, this lands harder than any demo scenario:

1. **New inspection → Camera**
2. Capture the **front panel**
3. Capture the **back declaration block** and set its panel to *Back*
4. Run analysis

Real packaging usually produces a mix of passes, genuine findings and review items —
which is exactly the honest picture. If readability comes back below 60, say so and
re-shoot; that is the system working, not failing.

## Questions you will be asked

**"Is this just ChatGPT reading a label?"**
No. Compliance is decided by deterministic Python validators over a versioned rule
file. The LLM is optional, off by default, and may only propose values for fields the
regex engine missed — each of which must appear verbatim in the OCR text or it is
discarded. It is never asked whether something is compliant.

**"How do you know these are the real rules?"**
Every rule carries its legal reference, source and version. The text was transcribed
from the official rules as amended to 31.10.2021; a copy is in `legal/`. The Rule
Repository page shows all 22 with sources and offers a JSON download.

**"Can it really measure font size?"**
Not from a photograph alone, and it says so. It reports pixels, and converts to
millimetres only when an inspector supplies a physical calibration — and even then
labels the result an automated estimate, not a field-verified measurement.

**"What if the OCR is wrong?"**
Every extracted value carries a confidence and a link to the pixels it came from.
Low-confidence extractions are routed to human review rather than acted on, and the
inspector can see the exact crop to check it.

**"Is the demo data real?"**
No, and it is watermarked as synthetic on every image and report. The pipeline
running over it is entirely real.
