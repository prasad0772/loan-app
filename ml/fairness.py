"""Responsible AI subgroup fairness auditing across non-protected lending dimensions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _group_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float | int]:
    y_pred = (y_prob >= threshold).astype(int)
    approved = y_pred == 0
    pos = y_true == 1
    neg = y_true == 0
    tpr = float(((y_pred == 1) & pos).sum() / max(pos.sum(), 1))
    fpr = float(((y_pred == 1) & neg).sum() / max(neg.sum(), 1))
    brier = float(np.mean((y_true - y_prob) ** 2))
    return {
        "count": int(len(y_true)),
        "default_rate_pct": round(float(y_true.mean() * 100.0), 1),
        "approval_rate_pct": round(float(approved.mean() * 100.0), 1),
        "tpr": round(tpr, 4),
        "fpr": round(fpr, 4),
        "brier": round(brier, 4),
    }


def audit_attribute(
    df_meta: pd.DataFrame,
    group_col: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.40,
) -> dict[str, Any]:
    """Compute approval parity, TPR/FPR gaps, and Disparate Impact Ratio across subgroups."""
    groups: list[dict[str, Any]] = []
    values = df_meta[group_col].astype(str)
    for grp in sorted(values.unique()):
        mask = (values == grp).to_numpy()
        if mask.sum() < 20:
            continue
        metrics = _group_metrics(y_true[mask], y_prob[mask], threshold)
        groups.append({"group": grp, **metrics})

    if not groups:
        return {
            "attribute": group_col,
            "groups": [],
            "disparate_impact_ratio": 1.0,
            "tpr_gap": 0.0,
            "fpr_gap": 0.0,
            "status": "insufficient_data",
        }

    approval_rates = [g["approval_rate_pct"] for g in groups]
    max_app = max(approval_rates) if max(approval_rates) > 0 else 1.0
    dir_ratio = min(approval_rates) / max_app
    tpr_gap = max(g["tpr"] for g in groups) - min(g["tpr"] for g in groups)
    fpr_gap = max(g["fpr"] for g in groups) - min(g["fpr"] for g in groups)
    status = "pass" if 0.80 <= dir_ratio <= 1.25 else "review"

    return {
        "attribute": group_col,
        "groups": groups,
        "disparate_impact_ratio": round(dir_ratio, 3),
        "tpr_gap": round(tpr_gap, 4),
        "fpr_gap": round(fpr_gap, 4),
        "status": status,
    }


def run_fairness_audit(
    raw_test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.40,
) -> dict[str, Any]:
    """Audit model outputs across loan purpose, home ownership, and experience bands."""
    meta = raw_test_df[["purpose", "home_ownership", "emp_length"]].copy()
    meta["experience_band"] = pd.cut(
        meta["emp_length"].astype(float),
        bins=[-0.1, 3.0, 7.0, 100.0],
        labels=["0-3 yrs", "3-7 yrs", "7+ yrs"],
    ).astype(str)

    audits = [
        audit_attribute(meta, "home_ownership", y_true, y_prob, threshold),
        audit_attribute(meta, "experience_band", y_true, y_prob, threshold),
        audit_attribute(meta, "purpose", y_true, y_prob, threshold),
    ]
    return {
        "threshold_pct": round(threshold * 100.0, 0),
        "protected_attributes_note": (
            "No protected demographic attributes (gender, caste, religion, age) are collected or used. "
            "Audits cover lending/stability cohorts to detect proxy disparity using the 80% four-fifths rule."
        ),
        "audits": audits,
    }
