"""Portfolio-level analytics aggregations computed from stored SQLAlchemy Application rows."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from ml.config import PURPOSE_LABELS
from ml.models import Application, ReviewEvent


def build_portfolio_analytics(
    apps: list[Application], review_events: list[ReviewEvent] | None = None
) -> dict[str, Any]:
    total = len(apps)
    if total == 0:
        return {
            "total": 0,
            "approved": 0,
            "review": 0,
            "rejected": 0,
            "avg_pd_pct": 0.0,
            "total_ead": 0.0,
            "total_expected_loss": 0.0,
            "override_rate_pct": 0.0,
            "pd_histogram": [],
            "by_purpose": [],
            "by_risk_tier": [],
            "daily_trend": [],
            "funnel": [],
        }

    approved = sum(1 for a in apps if a.decision_tone == "approved")
    review = sum(1 for a in apps if a.decision_tone == "review")
    rejected = sum(1 for a in apps if a.decision_tone == "rejected")
    avg_pd = sum(float(a.risk_pct) for a in apps) / total
    total_ead = sum(float(a.recommended_loan or 0.0) for a in apps)
    total_el = sum(float(a.expected_loss or 0.0) for a in apps)

    overrides = sum(1 for a in apps if a.final_decision and a.final_decision != a.decision)
    override_rate = (overrides / total) * 100.0

    # PD Histogram (10 bins of 10%)
    bins = [0] * 10
    for a in apps:
        b = min(9, max(0, int(float(a.risk_pct) // 10)))
        bins[b] += 1
    pd_histogram = [{"label": f"{i * 10}-{(i + 1) * 10}%", "count": bins[i]} for i in range(10)]

    # Breakdown by purpose
    purpose_groups: dict[str, list[Application]] = defaultdict(list)
    for a in apps:
        purpose_groups[str(a.purpose or "other")].append(a)
    by_purpose = sorted(
        [
            {
                "purpose": PURPOSE_LABELS.get(p, p.title()),
                "count": len(grp),
                "avg_pd_pct": round(sum(float(x.risk_pct) for x in grp) / len(grp), 1),
                "avg_ticket": round(sum(float(x.requested_loan) for x in grp) / len(grp), 0),
                "total_el": round(sum(float(x.expected_loss or 0.0) for x in grp), 0),
            }
            for p, grp in purpose_groups.items()
        ],
        key=lambda r: r["count"],
        reverse=True,
    )

    # Breakdown by risk tier
    tiers = ["Low", "Medium", "High", "Very High"]
    by_risk_tier = [{"tier": t, "count": sum(1 for a in apps if a.risk_category == t)} for t in tiers]

    # Daily volume trend (last 14 dates)
    day_groups: dict[str, list[Application]] = defaultdict(list)
    for a in apps:
        day_str = a.created_at.strftime("%Y-%m-%d") if a.created_at else "unknown"
        day_groups[day_str].append(a)
    daily_trend = [
        {
            "date": d,
            "count": len(grp),
            "approved": sum(1 for x in grp if x.decision_tone == "approved"),
            "rejected": sum(1 for x in grp if x.decision_tone == "rejected"),
        }
        for d, grp in sorted(day_groups.items())[-14:]
    ]

    funnel = [
        {"stage": "Submitted", "count": total, "pct": 100.0},
        {
            "stage": "Passed Auto-Decline (<60% PD)",
            "count": total - rejected,
            "pct": round((total - rejected) / total * 100.0, 1),
        },
        {"stage": "Manual Review Queue", "count": review, "pct": round(review / total * 100.0, 1)},
        {"stage": "Approved / Secured Approval", "count": approved, "pct": round(approved / total * 100.0, 1)},
    ]

    return {
        "total": total,
        "approved": approved,
        "review": review,
        "rejected": rejected,
        "avg_pd_pct": round(avg_pd, 2),
        "total_ead": round(total_ead, 2),
        "total_expected_loss": round(total_el, 2),
        "override_rate_pct": round(override_rate, 1),
        "pd_histogram": pd_histogram,
        "by_purpose": by_purpose,
        "by_risk_tier": by_risk_tier,
        "daily_trend": daily_trend,
        "funnel": funnel,
    }
