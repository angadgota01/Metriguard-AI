"""Demo data seeding.

Runs the five demonstration scenarios through the *real* pipeline (genuine OCR,
genuine rule evaluation) and persists the results, then derives a short
synthetic inspection history so the dashboard and analytics pages have
something meaningful to show on a fresh deployment.

Everything written here is flagged ``is_demo=True`` and is labelled as
synthetic in the UI. Seeding is idempotent and never fatal.
"""

from __future__ import annotations

import logging
import random
from datetime import timedelta

from sqlalchemy import select

from ..core.database import session_scope
from ..core.enums import InspectionStatus, Severity, ViolationStatus
from ..core.models import Inspection, User, Violation, utcnow
from ..core.security import new_reference
from ..pipeline import UploadedImage, persist_inspection, run_inspection
from .generator import cached_scenarios, scenario_calibration

logger = logging.getLogger(__name__)

#: Marks inspections fabricated purely to populate dashboard trends.
SYNTHETIC_HISTORY = "SYNTHETIC_HISTORY"

#: Locations used for the synthetic history, so filters have real variety.
DEMO_LOCATIONS = [
    "Metro Retail, Koramangala, Bengaluru",
    "FreshMart Supermarket, Indiranagar, Bengaluru",
    "DailyNeeds Hypermarket, Whitefield, Bengaluru",
    "QuickShop, Jayanagar, Bengaluru",
    "Online marketplace listing audit",
    "Wholesale Depot, Yeshwanthpur, Bengaluru",
]


def demo_data_exists() -> bool:
    with session_scope() as session:
        row = session.execute(
            select(Inspection.id).where(Inspection.is_demo.is_(True)).limit(1)
        ).first()
        return row is not None


def _seed_engine(build_engine):
    """Online engine for demo data; local only when explicitly allowed (tests)."""
    import os

    from ..perception.gemini_engine import gemini_configured, groq_configured

    if gemini_configured():
        return build_engine("gemini")
    if groq_configured():
        return build_engine("groq")
    if os.environ.get("ALLOW_LOCAL_ENGINES", "").lower() in ("1", "true", "yes"):
        return build_engine()
    raise RuntimeError("No online model configured (GEMINI_API_KEY / GROQ_API_KEY).")


def seed_demo_data(*, force: bool = False, history_per_scenario: int = 3) -> int:
    """Seed demonstration inspections. Returns the number created."""
    if not force and demo_data_exists():
        logger.info("Demo data already present; skipping seed.")
        return 0

    from ..perception.ocr_engine import build_engine

    try:
        engine = _seed_engine(build_engine)
    except RuntimeError:
        logger.exception("Cannot seed demo data without an OCR engine")
        return 0

    with session_scope() as session:
        users = list(session.execute(select(User)).scalars())
    inspectors = [u for u in users if u.role in ("INSPECTOR", "SENIOR_INSPECTOR")] or users
    if not inspectors:
        logger.warning("No users available to attribute demo inspections to.")
        return 0

    rng = random.Random(20260912)  # deterministic demo data
    created = 0
    seeded_ids: list[int] = []

    for index, scenario in enumerate(cached_scenarios()):
        uploads = [
            UploadedImage(filename=name, data=data, category=category)
            for name, category, data in scenario.images
        ]
        try:
            outcome = run_inspection(
                uploads,
                ocr_engine=engine,
                calibration=scenario_calibration(scenario),
                demo_scenario=scenario.key,
            )
            inspector = inspectors[index % len(inspectors)]
            inspection_id, _ = persist_inspection(
                outcome,
                user_id=inspector.id,
                username=inspector.username,
                location=DEMO_LOCATIONS[index % len(DEMO_LOCATIONS)],
                remarks=f"Demonstration scenario: {scenario.title}",
                is_demo=True,
            )
            seeded_ids.append(inspection_id)
            created += 1
        except Exception:
            logger.exception("Failed to seed scenario %s", scenario.key)

    created += _seed_history(seeded_ids, inspectors, rng, history_per_scenario)
    logger.info("Seeded %d demo inspection(s).", created)
    return created


def _seed_history(
    source_ids: list[int], inspectors: list[User], rng: random.Random, copies: int
) -> int:
    """Derive dated historical records from the seeded inspections.

    These are copies of genuine pipeline results with varied dates, inspectors
    and locations. They exist only to populate trend charts and are labelled
    ``SYNTHETIC_HISTORY`` so they are never mistaken for real inspections.
    """
    if not source_ids or copies <= 0:
        return 0

    created = 0
    now = utcnow()

    with session_scope() as session:
        for source_id in source_ids:
            source = session.get(Inspection, source_id)
            if source is None:
                continue

            for n in range(copies):
                days_ago = rng.randint(1, 85)
                stamp = now - timedelta(days=days_ago, hours=rng.randint(0, 20))
                inspector = rng.choice(inspectors)

                # Jitter the score slightly so trends are not flat lines.
                jitter = rng.uniform(-6.0, 6.0)
                score = max(0.0, min(100.0, source.compliance_score + jitter))

                clone = Inspection(
                    reference=new_reference("INS"),
                    product_id=source.product_id,
                    inspector_id=inspector.id,
                    status=InspectionStatus.COMPLETED.value,
                    verdict=source.verdict,
                    compliance_score=round(score, 1),
                    completeness_score=source.completeness_score,
                    content_score=source.content_score,
                    readability_score=source.readability_score,
                    consistency_score=source.consistency_score,
                    product_category=source.product_category,
                    category_confidence=source.category_confidence,
                    is_imported=source.is_imported,
                    location=rng.choice(DEMO_LOCATIONS),
                    remarks="Synthetic historical record for dashboard illustration.",
                    ruleset_version=source.ruleset_version,
                    ocr_engine=source.ocr_engine,
                    processing_ms=source.processing_ms,
                    is_demo=True,
                    demo_scenario=SYNTHETIC_HISTORY,
                    created_at=stamp,
                    completed_at=stamp,
                )
                session.add(clone)
                session.flush()

                _clone_violations(session, source, clone, inspector, rng, stamp)
                created += 1

    return created


def _clone_violations(session, source, clone, inspector, rng, stamp) -> None:
    """Copy the source inspection's violations, with varied review outcomes."""
    originals = list(
        session.execute(
            select(Violation).where(Violation.inspection_id == source.id)
        ).scalars()
    )
    for original in originals:
        # Spread statuses so the review queue and analytics look realistic.
        status = rng.choices(
            [
                ViolationStatus.CONFIRMED.value,
                ViolationStatus.AI_FLAGGED.value,
                ViolationStatus.DISMISSED.value,
                ViolationStatus.REQUIRES_FIELD_VERIFICATION.value,
            ],
            weights=[0.45, 0.25, 0.15, 0.15],
        )[0]
        session.add(
            Violation(
                violation_ref=new_reference("VIO"),
                inspection_id=clone.id,
                rule_id=original.rule_id,
                severity=original.severity,
                field=original.field,
                expected=original.expected,
                detected=original.detected,
                reason=original.reason,
                confidence=original.confidence,
                status=status,
                legal_reference=original.legal_reference,
                recommended_action=original.recommended_action,
                created_at=stamp,
            )
        )
    session.flush()


def clear_demo_data() -> int:
    """Delete every demo inspection. Returns the number removed."""
    with session_scope() as session:
        rows = list(
            session.execute(
                select(Inspection).where(Inspection.is_demo.is_(True))
            ).scalars()
        )
        for row in rows:
            # Violations reference checks and OCR rows that are their siblings
            # under the inspection; remove them first (see delete_inspection).
            row.violations.clear()
        session.flush()
        for row in rows:
            session.delete(row)
        return len(rows)
