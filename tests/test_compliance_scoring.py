"""Compliance scoring, verdict derivation and font-size honesty."""

from __future__ import annotations

import pytest

from metriguard.compliance.engine import evaluate
from metriguard.compliance.scoring import (
    COMPONENT_WEIGHTS, REVIEW_CREDIT, compute_score, derive_verdict,
)
from metriguard.core.enums import CheckResult as CR, ComplianceVerdict, Severity
from metriguard.vision.font_analysis import (
    FontVerdict, PackageShape, RULE7_TABLE_I, assess_font,
    calibration_from_known_width, pdp_area_sqcm, required_height_mm,
)

from .helpers import build_context
from .test_rule_engine import COMPLIANT


def test_component_weights_sum_to_one():
    assert sum(COMPONENT_WEIGHTS.values()) == pytest.approx(1.0)


def test_compliant_label_scores_highly(pages_factory):
    result = evaluate(build_context(pages_factory(COMPLIANT)))
    score = compute_score(result.evaluations, readability_score=90.0)

    assert score.overall >= 80
    assert score.completeness >= 90
    assert score.verdict in (
        ComplianceVerdict.COMPLIANT, ComplianceVerdict.REVIEW_REQUIRED
    )


def test_missing_declarations_score_poorly(pages_factory):
    result = evaluate(build_context(pages_factory([
        "BRAND", "Net Quantity: 200 g", "Ingredients: flour",
    ])))
    score = compute_score(result.evaluations, readability_score=90.0)

    assert score.overall < 60
    assert score.verdict is ComplianceVerdict.NON_COMPLIANT


def test_score_is_always_within_bounds(pages_factory):
    for lines in ([], ["BRAND"], COMPLIANT):
        result = evaluate(build_context(pages_factory(lines or ["X"])))
        score = compute_score(result.evaluations, readability_score=50.0)
        for value in (
            score.overall, score.completeness, score.content,
            score.readability, score.consistency,
        ):
            assert 0.0 <= value <= 100.0


def test_scoring_methodology_is_published(pages_factory):
    """The brief requires a transparent, documented score."""
    result = evaluate(build_context(pages_factory(COMPLIANT)))
    score = compute_score(result.evaluations, readability_score=88.0)

    assert score.rationale
    assert any("0.40" in line for line in score.rationale)
    assert set(score.as_dict()) == {
        "Declaration completeness", "Content validation",
        "Readability indicator", "Cross-source consistency",
    }


def test_human_review_earns_partial_credit_not_zero():
    """A question is not a proven defect."""
    class FakeEval:
        def __init__(self, result, severity=Severity.MEDIUM, category="Price"):
            self.result = result
            self.severity = severity
            self.rule = {"category": category}

    all_review = compute_score(
        [FakeEval(CR.REQUIRES_HUMAN_REVIEW) for _ in range(4)], readability_score=100.0
    )
    all_fail = compute_score(
        [FakeEval(CR.FAIL) for _ in range(4)], readability_score=100.0
    )
    assert all_review.completeness == pytest.approx(REVIEW_CREDIT * 100)
    assert all_review.overall > all_fail.overall


def test_not_applicable_rules_are_excluded_from_scoring():
    class FakeEval:
        def __init__(self, result, severity=Severity.MEDIUM, category="Identity"):
            self.result = result
            self.severity = severity
            self.rule = {"category": category}

    score = compute_score(
        [FakeEval(CR.PASS), FakeEval(CR.NOT_APPLICABLE), FakeEval(CR.NOT_APPLICABLE)],
        readability_score=100.0,
    )
    assert score.completeness == 100.0


# --------------------------------------------------------------------------- #
# Verdicts
# --------------------------------------------------------------------------- #
class _Eval:
    def __init__(self, result, severity=Severity.HIGH):
        self.result = result
        self.severity = severity
        self.rule = {"category": "Price"}


def test_verdicts_reflect_the_worst_outcome():
    assert derive_verdict([_Eval(CR.PASS)], 95) is ComplianceVerdict.COMPLIANT
    assert derive_verdict(
        [_Eval(CR.FAIL, Severity.CRITICAL)], 40
    ) is ComplianceVerdict.NON_COMPLIANT
    assert derive_verdict(
        [_Eval(CR.REQUIRES_HUMAN_REVIEW)], 85
    ) is ComplianceVerdict.REVIEW_REQUIRED
    assert derive_verdict([], 0) is ComplianceVerdict.INCONCLUSIVE
    assert derive_verdict(
        [_Eval(CR.NOT_APPLICABLE)], 0
    ) is ComplianceVerdict.INCONCLUSIVE


def test_a_lone_low_or_medium_failure_does_not_read_as_non_compliant():
    """A lone LOW or MEDIUM failure routes to REVIEW_REQUIRED, not NON_COMPLIANT."""
    verdict_low = derive_verdict([_Eval(CR.PASS), _Eval(CR.FAIL, Severity.LOW)], 92)
    assert verdict_low is ComplianceVerdict.REVIEW_REQUIRED
    verdict_med = derive_verdict([_Eval(CR.FAIL, Severity.MEDIUM)], 40)
    assert verdict_med is ComplianceVerdict.REVIEW_REQUIRED


def test_high_score_with_severe_failures_routes_to_review_required():
    """Even CRITICAL or multiple HIGH failures require review when overall > 50."""
    assert derive_verdict(
        [_Eval(CR.FAIL, Severity.CRITICAL)], 60
    ) is ComplianceVerdict.REVIEW_REQUIRED
    assert derive_verdict(
        [_Eval(CR.FAIL, Severity.HIGH), _Eval(CR.FAIL, Severity.HIGH)], 55
    ) is ComplianceVerdict.REVIEW_REQUIRED


def test_low_score_with_severe_failures_is_non_compliant():
    """NON_COMPLIANT requires overall <= 50 and CRITICAL or >=2 HIGH failures."""
    assert derive_verdict(
        [_Eval(CR.FAIL, Severity.HIGH)], 40
    ) is ComplianceVerdict.REVIEW_REQUIRED
    assert derive_verdict(
        [_Eval(CR.FAIL, Severity.HIGH), _Eval(CR.FAIL, Severity.HIGH)], 45
    ) is ComplianceVerdict.NON_COMPLIANT
    assert derive_verdict(
        [_Eval(CR.FAIL, Severity.CRITICAL)], 50
    ) is ComplianceVerdict.NON_COMPLIANT


# --------------------------------------------------------------------------- #
# Rule 7 font geometry
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "area,expected_mm",
    [(20, 1.0), (50, 1.0), (75, 1.5), (100, 1.5), (300, 2.5),
     (500, 2.5), (1500, 4.0), (2500, 4.0), (5000, 6.0)],
)
def test_rule7_table_lookup_matches_the_gazette(area, expected_mm):
    assert required_height_mm(area).min_height_mm == expected_mm


@pytest.mark.parametrize(
    "area,expected_mm", [(20, 1.5), (75, 3.0), (300, 4.0), (1500, 6.0), (5000, 6.0)]
)
def test_rule7_moulded_column(area, expected_mm):
    assert required_height_mm(area, moulded=True).min_height_mm == expected_mm


def test_rule7_table_is_monotonic():
    heights = [row[1] for row in RULE7_TABLE_I]
    assert heights == sorted(heights)


def test_pdp_area_formulas_follow_rule_7_4():
    import math

    assert pdp_area_sqcm(PackageShape.RECTANGULAR, width_cm=10, height_cm=15) == 150
    cylinder = pdp_area_sqcm(PackageShape.CYLINDRICAL, diameter_cm=7, height_cm=12)
    assert cylinder == pytest.approx(0.40 * 12 * math.pi * 7)
    assert pdp_area_sqcm(PackageShape.OTHER, total_surface_sqcm=500) == 200


def test_uncalibrated_font_check_refuses_to_claim_millimetres():
    """The core honesty guarantee: pixels are not millimetres."""
    measurement = assess_font(
        text="MRP Rs. 249.00", char_height_px=9.0, avg_char_width_px=5.0,
        mm_per_px=None, requirement=None,
    )
    assert measurement.verdict is FontVerdict.REQUIRES_FIELD_VERIFICATION
    assert measurement.estimated_height_mm is None
    assert "cannot be reliably determined" in measurement.explanation
    assert "9.0 pixels" in measurement.explanation


def test_calibrated_font_check_labels_itself_an_estimate():
    requirement = required_height_mm(432.0)
    mm_per_px = calibration_from_known_width(1000, 180.0)

    measurement = assess_font(
        text="MRP Rs. 249.00", char_height_px=30.0, avg_char_width_px=14.0,
        mm_per_px=mm_per_px, requirement=requirement,
    )
    assert measurement.verdict is FontVerdict.COMPLIANT_ESTIMATE
    assert measurement.estimated_height_mm == pytest.approx(5.4, abs=0.1)
    assert "automated estimate" in measurement.explanation.lower()
    assert "not a field-verified measurement" in measurement.explanation


def test_font_below_threshold_is_reported_as_an_estimate_only():
    requirement = required_height_mm(432.0)  # requires 2.5 mm
    measurement = assess_font(
        text="Consumer Care", char_height_px=8.0, avg_char_width_px=4.0,
        mm_per_px=calibration_from_known_width(1000, 180.0), requirement=requirement,
    )
    assert measurement.verdict is FontVerdict.BELOW_THRESHOLD_ESTIMATE
    assert measurement.shortfall_mm > 0


def test_narrow_glyphs_are_exempt_from_the_width_ratio():
    """Rule 7(3) excepts '1', 'i', 'I' and 'l'."""
    narrow = assess_font(text="111", char_height_px=30.0, avg_char_width_px=4.0)
    assert narrow.width_ratio_ok is None

    normal = assess_font(text="MRP 249", char_height_px=30.0, avg_char_width_px=4.0)
    assert normal.width_ratio_ok is False


def test_calibration_rejects_nonsense_inputs():
    assert calibration_from_known_width(0, 100.0) is None
    assert calibration_from_known_width(1000, 0.0) is None
    assert calibration_from_known_width(1000, -5.0) is None
