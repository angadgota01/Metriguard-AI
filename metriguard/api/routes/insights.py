"""Dashboard, analytics, products, rules and risk targeting."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status

from ...compliance.engine import load_ruleset
from ...core.repository import (
    dashboard_summary, inspections_df, product_history, product_violation_history,
    products_df, rule_pass_rates, violations_df,
)
from ..deps import CurrentUser, require
from ..util import jsonable, records

router = APIRouter(tags=["insights"])

VERDICTS = ["COMPLIANT", "NON_COMPLIANT", "REVIEW_REQUIRED", "INCONCLUSIVE"]
SEVERITIES = ["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"]


def _counts(series: pd.Series, order: list[str] | None = None) -> list[dict]:
    if series is None or series.empty:
        return []
    vc = series.fillna("Unknown").value_counts()
    keys = [k for k in (order or []) if k in vc.index] + [k for k in vc.index if k not in (order or [])]
    return [{"key": str(k), "count": int(vc[k])} for k in keys]


def _activity(insp: pd.DataFrame, days: int) -> list[dict]:
    """Daily inspection counts per verdict over the trailing window."""
    end = datetime.now(timezone.utc).date()
    start = end - timedelta(days=days - 1)
    frame = {d: {v: 0 for v in VERDICTS} for d in pd.date_range(start, end).date}
    if not insp.empty:
        dates = pd.to_datetime(insp["created_at"], utc=True).dt.date
        for d, v in zip(dates, insp["verdict"]):
            if d in frame and v in frame[d]:
                frame[d][v] += 1
    return [{"date": d.isoformat(), **counts} for d, counts in frame.items()]


def _top_rules(viol: pd.DataFrame, n: int = 8) -> list[dict]:
    if viol.empty:
        return []
    grouped = viol.groupby(["rule_id", "rule_title"]).size().sort_values(ascending=False).head(n)
    return [{"rule_id": r, "title": t, "count": int(c)} for (r, t), c in grouped.items()]


def _risk(insp: pd.DataFrame, viol: pd.DataFrame) -> pd.DataFrame:
    from ...compliance.risk import risk_table

    return risk_table(insp, viol)


@router.get("/dashboard")
def dashboard(include_demo: bool = True, _: CurrentUser = Depends(require("inspection.view"))) -> dict:
    insp = inspections_df(include_demo)
    viol = violations_df(include_demo)
    summary = {k: jsonable(v) for k, v in dashboard_summary(include_demo).items()}

    risk = _risk(insp, viol)
    top_risk = records(risk.head(1))[0] if not risk.empty else None
    top_rules = _top_rules(viol, 8)
    total_findings = int(len(viol))

    bench = None
    try:
        from ...dataset.benchmark import results_frame, summarise
        from ...perception.ocr_engine import available_engines

        for key in ("rapidocr", "custom"):
            if key in available_engines():
                s = summarise(results_frame(key))
                if s:
                    bench = {"engine": key, **s}
                    break
    except Exception:  # pragma: no cover - benchmark is optional
        bench = None

    recent = records(insp.head(8), [
        "id", "reference", "created_at", "verdict", "compliance_score", "product", "inspector",
        "location", "is_demo",
    ])
    return {
        "summary": summary,
        "activity": _activity(insp, 30),
        "verdicts": _counts(insp["verdict"] if not insp.empty else pd.Series(dtype=str), VERDICTS),
        "severities": _counts(viol["severity"] if not viol.empty else pd.Series(dtype=str), SEVERITIES),
        "finding_categories": _counts(viol["category"] if not viol.empty else pd.Series(dtype=str)),
        "product_categories": _counts(insp["product_category"] if not insp.empty else pd.Series(dtype=str)),
        "top_rules": top_rules,
        "recent": recent,
        "insights": {
            "top_risk": top_risk,
            "top_rule": ({**top_rules[0], "share": round(100 * top_rules[0]["count"] / total_findings, 1)}
                         if top_rules and total_findings else None),
            "benchmark": bench,
        },
    }


@router.get("/analytics")
def analytics(include_demo: bool = True, _: CurrentUser = Depends(require("inspection.view"))) -> dict:
    insp = inspections_df(include_demo)
    viol = violations_df(include_demo)

    components = {}
    if not insp.empty:
        for col, label in (
            ("completeness_score", "Declaration completeness"), ("content_score", "Content validation"),
            ("readability_score", "Readability"), ("consistency_score", "Cross-source consistency"),
            ("compliance_score", "Overall indicator"),
        ):
            components[label] = round(float(insp[col].mean()), 1)

    manufacturers = []
    if not insp.empty:
        named = insp.assign(manufacturer=insp["manufacturer"].fillna("").str.strip())
        named = named[named["manufacturer"] != ""]
        if not named.empty:
            agg = named.groupby("manufacturer").agg(
                inspections=("id", "count"), avg_score=("compliance_score", "mean"),
                non_compliant=("verdict", lambda s: int((s == "NON_COMPLIANT").sum())),
            )
            if not viol.empty:
                vf = viol.assign(manufacturer=viol["manufacturer"].fillna("").str.strip())
                agg = agg.join(vf.groupby("manufacturer").size().rename("findings"), how="left")
            agg = agg.fillna({"findings": 0}).reset_index().sort_values("avg_score")
            agg["avg_score"] = agg["avg_score"].round(1)
            manufacturers = records(agg)

    severity_by_category = []
    if not viol.empty:
        pivot = viol.pivot_table(index="category", columns="severity", values="id",
                                 aggfunc="count", fill_value=0)
        for cat, row in pivot.iterrows():
            severity_by_category.append({"category": cat, **{s: int(row.get(s, 0)) for s in SEVERITIES}})

    rates = rule_pass_rates()
    return {
        "activity": _activity(insp, 90),
        "components": components,
        "verdicts": _counts(insp["verdict"] if not insp.empty else pd.Series(dtype=str), VERDICTS),
        "severities": _counts(viol["severity"] if not viol.empty else pd.Series(dtype=str), SEVERITIES),
        "statuses": _counts(viol["status"] if not viol.empty else pd.Series(dtype=str)),
        "product_categories": _counts(insp["product_category"] if not insp.empty else pd.Series(dtype=str)),
        "top_rules": _top_rules(viol, 12),
        "severity_by_category": severity_by_category,
        "manufacturers": manufacturers,
        "rule_pass_rates": records(rates, ["rule_id", "title", "category", "PASS", "FAIL",
                                           "REQUIRES_HUMAN_REVIEW", "assessed", "pass_rate"]),
        "totals": {"inspections": int(len(insp)), "findings": int(len(viol))},
    }


@router.get("/products")
def products(_: CurrentUser = Depends(require("inspection.view"))) -> list[dict]:
    return records(products_df(), [
        "id", "product", "brand_name", "generic_name", "manufacturer", "category", "is_imported",
        "country_of_origin", "net_quantity", "last_mrp", "inspections", "avg_score",
        "last_inspected", "is_demo",
    ])


@router.get("/products/{product_id}")
def product(product_id: int, _: CurrentUser = Depends(require("inspection.view"))) -> dict:
    df = products_df()
    row = df[df["id"] == product_id] if not df.empty else df
    if row.empty:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Product not found.")
    viol = product_violation_history(product_id)
    recurring = []
    if not viol.empty:
        vc = viol.groupby(["rule_id", "rule_title"]).size().sort_values(ascending=False)
        recurring = [{"rule_id": r, "title": t, "count": int(c)} for (r, t), c in vc.items()]
    return {
        "product": records(row)[0],
        "history": records(product_history(product_id)),
        "violations": records(viol),
        "recurring": recurring,
    }


@router.get("/rules")
def rules(_: CurrentUser = Depends(require("rules.view"))) -> dict:
    from ...vision.font_analysis import RULE7_TABLE_I

    ruleset = load_ruleset()
    rates = {r["rule_id"]: r for r in records(rule_pass_rates())}
    out = []
    for rule in ruleset.get("rules", []):
        stats = rates.get(rule["rule_id"], {})
        out.append({
            **{k: v for k, v in rule.items() if k != "applicability_spec"},
            "applicability_mode": (rule.get("applicability_spec") or {}).get("mode", ""),
            "applicability_spec": rule.get("applicability_spec"),
            "stats": {
                "assessed": stats.get("assessed", 0), "pass_rate": stats.get("pass_rate"),
                "fail": stats.get("FAIL", 0), "review": stats.get("REQUIRES_HUMAN_REVIEW", 0),
            },
        })
    return {
        "ruleset": {k: v for k, v in ruleset.items() if k != "rules"},
        "rules": out,
        "table_i": [
            {"upper_sqcm": u, "normal_mm": n, "moulded_mm": m, "band": label}
            for u, n, m, label in RULE7_TABLE_I
        ],
    }


@router.get("/risk")
def risk(include_demo: bool = True, _: CurrentUser = Depends(require("inspection.view"))) -> dict:
    from ...compliance.risk import WEIGHTS

    insp = inspections_df(include_demo)
    viol = violations_df(include_demo)
    table = _risk(insp, viol)
    rows = records(table)
    return {
        "rows": rows,
        "weights": WEIGHTS,
        "bands": {b: sum(1 for r in rows if r["risk_band"] == b) for b in ("High", "Elevated", "Moderate", "Low")},
        "repeat_offenders": sum(1 for r in rows if r.get("repeat_rules")),
    }
