"""Compliance scoring.

The score is a **transparent triage aid**, not a legal conclusion. Its purpose
is to help an enforcement officer rank a queue of inspections. Methodology is
published in ``docs/RULE_ENGINE.md`` and surfaced in the UI.

Four published components, then a weighted overall:

======================  =======================================================
Declaration completeness  Are the applicable mandatory declarations present?
Content validation        Are the values well-formed and internally consistent?
Readability indicator     Machine-generated legibility signal.
Cross-source consistency  Package vs e-commerce listing agreement.
======================  =======================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..core.enums import CheckResult as CR
from ..core.enums import ComplianceVerdict, Severity

#: Overall = weighted sum of the four components.
COMPONENT_WEIGHTS = {
    "completeness": 0.40,
    "content": 0.25,
    "readability": 0.20,
    "consistency": 0.15,
}

#: Rule categories that count toward "declaration completeness".
PRESENCE_CATEGORIES = {"Identity", "Quantity", "Price", "Date", "Consumer Care"}
#: Rule categories that count toward "content validation".
CONTENT_CATEGORIES = {"Price", "Quantity", "Date", "Consumer Care", "Presentation"}
#: Rule categories that count toward "cross-source consistency".
CONSISTENCY_CATEGORIES = {"E-Commerce"}

#: A REQUIRES_HUMAN_REVIEW outcome earns partial credit: it is an open question,
#: not a proven defect.
REVIEW_CREDIT = 0.5

#: Maximum overall compliance score at which a ``NON_COMPLIANT`` verdict may be
#: issued. Higher-scoring labels with failures route to ``REVIEW_REQUIRED``.
NON_COMPLIANT_MAX_SCORE = 50.0

#: Minimum number of HIGH-or-worse failures required for ``NON_COMPLIANT`` when
#: there is no CRITICAL failure.
NON_COMPLIANT_MIN_HIGH_FAILURES = 2


@dataclass
class ScoreBreakdown:
    completeness: float = 100.0
    content: float = 100.0
    readability: float = 100.0
    consistency: float = 100.0
    overall: float = 100.0
    verdict: ComplianceVerdict = ComplianceVerdict.COMPLIANT
    penalty_applied: float = 0.0
    rationale: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, float]:
        return {
            "Declaration completeness": self.completeness,
            "Content validation": self.content,
            "Readability indicator": self.readability,
            "Cross-source consistency": self.consistency,
        }


def _component_score(results: list[CR]) -> float:
    """PASS = 1.0, REQUIRES_HUMAN_REVIEW = 0.5, FAIL = 0.0; N/A excluded."""
    scored = [r for r in results if r is not CR.NOT_APPLICABLE]
    if not scored:
        return 100.0
    earned = sum(
        1.0 if r is CR.PASS
        else REVIEW_CREDIT if r is CR.REQUIRES_HUMAN_REVIEW
        else 0.5 if r is CR.WARNING
        else 0.0
        for r in scored
    )
    return round(100.0 * earned / len(scored), 1)


def compute_score(
    evaluations: list, readability_score: float, consistency_score: float | None = None
) -> ScoreBreakdown:
    """Compute the four component scores and the overall indicator.

    ``evaluations`` is a list of :class:`~metriguard.compliance.engine.RuleEvaluation`.
    """
    presence_results: list[CR] = []
    content_results: list[CR] = []
    consistency_results: list[CR] = []

    for ev in evaluations:
        if ev.result is CR.NOT_APPLICABLE:
            continue
        category = ev.rule.get("category", "")
        if category in PRESENCE_CATEGORIES:
            presence_results.append(ev.result)
        if category in CONTENT_CATEGORIES:
            content_results.append(ev.result)
        if category in CONSISTENCY_CATEGORIES:
            consistency_results.append(ev.result)

    completeness = _component_score(presence_results)
    content = _component_score(content_results)
    consistency = (
        round(consistency_score, 1)
        if consistency_score is not None
        else _component_score(consistency_results)
    )

    overall = (
        COMPONENT_WEIGHTS["completeness"] * completeness
        + COMPONENT_WEIGHTS["content"] * content
        + COMPONENT_WEIGHTS["readability"] * readability_score
        + COMPONENT_WEIGHTS["consistency"] * consistency
    )

    # A single CRITICAL failure must not be averaged away by many passes.
    penalty = 0.0
    for ev in evaluations:
        if ev.result is CR.FAIL:
            penalty += min(12.0, ev.severity.weight * 0.4)
    overall = max(0.0, overall - penalty)

    breakdown = ScoreBreakdown(
        completeness=completeness,
        content=content,
        readability=round(readability_score, 1),
        consistency=consistency,
        overall=round(overall, 1),
        penalty_applied=round(penalty, 1),
    )
    breakdown.verdict = derive_verdict(evaluations, breakdown.overall)
    breakdown.rationale = _rationale(evaluations, breakdown)
    return breakdown


def derive_verdict(evaluations: list, overall: float) -> ComplianceVerdict:
    """Map evaluations onto a headline verdict.

    ``NON_COMPLIANT`` is reserved for low-scoring labels (``overall <=
    NON_COMPLIANT_MAX_SCORE``) with severe failures: at least one ``CRITICAL``
    failure or at least ``NON_COMPLIANT_MIN_HIGH_FAILURES`` ``HIGH``-or-worse
    failures. Other failures and unresolved review items route to
    ``REVIEW_REQUIRED``.
    """
    fails = [e for e in evaluations if e.result is CR.FAIL]
    reviews = [e for e in evaluations if e.result is CR.REQUIRES_HUMAN_REVIEW]
    assessed = [e for e in evaluations if e.result is not CR.NOT_APPLICABLE]

    if not assessed:
        return ComplianceVerdict.INCONCLUSIVE

    critical_fails = [e for e in fails if e.severity is Severity.CRITICAL]
    high_or_worse = [e for e in fails if e.severity.rank <= Severity.HIGH.rank]
    severe_enough = bool(critical_fails) or len(high_or_worse) >= NON_COMPLIANT_MIN_HIGH_FAILURES
    if overall <= NON_COMPLIANT_MAX_SCORE and severe_enough:
        return ComplianceVerdict.NON_COMPLIANT
    if fails or reviews:
        return ComplianceVerdict.REVIEW_REQUIRED
    if overall >= 70:
        return ComplianceVerdict.COMPLIANT
    return ComplianceVerdict.REVIEW_REQUIRED


def _rationale(evaluations: list, breakdown: ScoreBreakdown) -> list[str]:
    fails = [e for e in evaluations if e.result is CR.FAIL]
    reviews = [e for e in evaluations if e.result is CR.REQUIRES_HUMAN_REVIEW]
    passes = [e for e in evaluations if e.result is CR.PASS]
    na = [e for e in evaluations if e.result is CR.NOT_APPLICABLE]

    lines = [
        f"{len(passes)} check(s) passed, {len(fails)} failed, "
        f"{len(reviews)} require human review, {len(na)} not applicable.",
        f"Overall = 0.40×completeness + 0.25×content + 0.20×readability + "
        f"0.15×consistency, less a {breakdown.penalty_applied:.1f} point severity penalty.",
    ]
    by_severity: dict[Severity, int] = {}
    for ev in fails:
        by_severity[ev.severity] = by_severity.get(ev.severity, 0) + 1
    if by_severity:
        parts = ", ".join(
            f"{count} {sev.value}" for sev, count in
            sorted(by_severity.items(), key=lambda kv: kv[0].rank)
        )
        lines.append(f"Failed checks by severity: {parts}.")
    return lines
