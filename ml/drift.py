"""Pure-NumPy data drift monitoring using Population Stability Index (PSI) and KS statistic."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml.config import (
    DRIFT_MIN_SAMPLES,
    FEATURE_LABELS,
    PSI_HIGH_THRESHOLD,
    PSI_MODERATE_THRESHOLD,
)

MONITORED_FEATURES = (
    "annual_inc",
    "loan_amnt",
    "installment",
    "foir_ratio",
    "dti_ratio",
    "revol_util",
    "savings_months",
    "emp_length",
)


def build_reference_baseline(
    df: pd.DataFrame, features: tuple[str, ...] = MONITORED_FEATURES, n_bins: int = 10
) -> dict[str, Any]:
    """Capture quantile bin edges and proportions from training data for drift tracking."""
    baseline: dict[str, Any] = {}
    for col in features:
        if col not in df.columns:
            continue
        vals = df[col].dropna().astype(float).to_numpy()
        if len(vals) < 10:
            continue
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(vals, quantiles))
        if len(edges) < 3:
            continue
        counts, _ = np.histogram(vals, bins=edges)
        props = np.maximum(counts / max(counts.sum(), 1), 1e-4)
        props = props / props.sum()
        # Store compact 200-point quantile sample for fast KS test without shipping training CSV
        sample_q = np.quantile(vals, np.linspace(0.0, 1.0, 200))
        baseline[col] = {
            "edges": [round(float(e), 4) for e in edges],
            "expected_pct": [round(float(p), 6) for p in props],
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std()), 4),
            "ref_quantiles": [round(float(q), 4) for q in sample_q],
        }
    return baseline


def compute_psi(expected_props: np.ndarray, actual_counts: np.ndarray) -> float:
    """Compute Population Stability Index between expected and observed bin distributions."""
    actual = np.maximum(actual_counts / max(actual_counts.sum(), 1), 1e-4)
    actual = actual / actual.sum()
    expected = np.maximum(expected_props, 1e-4)
    expected = expected / expected.sum()
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def compute_ks_statistic(ref_sample: np.ndarray, live_sample: np.ndarray) -> float:
    """Pure-NumPy two-sample Kolmogorov-Smirnov statistic."""
    r = np.sort(ref_sample)
    lv = np.sort(live_sample)
    combined = np.sort(np.concatenate([r, lv]))
    cdf_r = np.searchsorted(r, combined, side="right") / max(len(r), 1)
    cdf_l = np.searchsorted(lv, combined, side="right") / max(len(lv), 1)
    return float(np.max(np.abs(cdf_r - cdf_l)))


def evaluate_drift(
    baseline: dict[str, Any],
    live_df: pd.DataFrame,
    min_samples: int = DRIFT_MIN_SAMPLES,
) -> dict[str, Any]:
    """Compare live application feature distributions against training baseline."""
    n_live = len(live_df)
    if not baseline or n_live < min_samples:
        return {
            "status": "insufficient_data",
            "live_samples": n_live,
            "min_samples_required": min_samples,
            "overall_psi_max": 0.0,
            "features": [],
            "message": f"Need at least {min_samples} evaluated applications to compute reliable PSI/KS drift (currently {n_live}).",
        }

    rows: list[dict[str, Any]] = []
    for col, ref in baseline.items():
        if col not in live_df.columns:
            continue
        vals = live_df[col].dropna().astype(float).to_numpy()
        if len(vals) < min_samples:
            continue
        edges = np.array(ref["edges"], dtype=float)
        # Extend outer edges to absorb out-of-range live inputs cleanly
        edges[0] = min(edges[0], float(vals.min()) - 1e-6)
        edges[-1] = max(edges[-1], float(vals.max()) + 1e-6)
        counts, _ = np.histogram(vals, bins=edges)
        expected = np.array(ref["expected_pct"], dtype=float)
        psi = compute_psi(expected, counts)
        ks = compute_ks_statistic(np.array(ref["ref_quantiles"], dtype=float), vals)

        if psi >= PSI_HIGH_THRESHOLD:
            status = "drift"
        elif psi >= PSI_MODERATE_THRESHOLD:
            status = "warning"
        else:
            status = "stable"

        rows.append(
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "train_mean": round(float(ref["mean"]), 2),
                "live_mean": round(float(vals.mean()), 2),
                "psi": round(psi, 4),
                "ks": round(ks, 4),
                "status": status,
            }
        )

    rows.sort(key=lambda r: r["psi"], reverse=True)
    max_psi = max((r["psi"] for r in rows), default=0.0)
    overall = (
        "drift" if max_psi >= PSI_HIGH_THRESHOLD else ("warning" if max_psi >= PSI_MODERATE_THRESHOLD else "stable")
    )
    return {
        "status": overall,
        "live_samples": n_live,
        "min_samples_required": min_samples,
        "overall_psi_max": round(max_psi, 4),
        "features": rows,
        "message": "",
    }
