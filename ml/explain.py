"""Exact TreeSHAP explainability using XGBoost native pred_contribs with Platt scaling."""

import math
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from ml.config import FEATURE_LABELS
from ml.features import format_inr


def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _format_feature_value(name: str, value: float) -> str:
    currency_fields = {
        "loan_amnt",
        "installment",
        "annual_inc",
        "monthly_debt",
        "savings",
        "existing_loan_remaining",
        "existing_loan_emi",
        "monthly_income",
        "total_monthly_obligations",
        "disposable_income",
    }
    pct_fields = {"revol_util"}
    ratio_pct_fields = {"dti_ratio", "current_emi_ratio", "foir_ratio"}
    binary_fields = {"collateral", "has_existing_loan"}

    if name in currency_fields:
        return format_inr(value)
    if name in pct_fields:
        return f"{value:.1f}%"
    if name in ratio_pct_fields:
        return f"{value * 100:.1f}%"
    if name in binary_fields or name.startswith("home_ownership_") or name.startswith("purpose_"):
        return "Yes" if value >= 0.5 else "No"
    if name in {"delinq_2yrs", "pub_rec", "total_acc"}:
        return str(int(round(value)))
    if name == "emp_length":
        return f"{value:.1f} yrs"
    if name == "existing_loan_tenure":
        return f"{int(round(value))} mo"
    if name == "savings_months":
        return f"{value:.1f} mo"
    return f"{value:.2f}"


def explain_prediction(
    booster: xgb.Booster,
    feature_df: pd.DataFrame,
    platt_coef: float = 1.0,
    platt_intercept: float = 0.0,
    top_k: int = 12,
) -> dict[str, Any]:
    """Compute exact per-applicant TreeSHAP values and calibrated log-odds breakdown.

    Because Platt calibration is an affine transformation of raw log-odds
    (`logit_cal = a * logit_raw + b`), scaling each TreeSHAP term by `a` and shifting
    the base term by `a * base_raw + b` preserves exact Shapley additivity:
        base_cal + sum(shap_cal_i) == logit_cal
    """
    feature_names = list(feature_df.columns)
    dmatrix = xgb.DMatrix(feature_df, feature_names=feature_names)

    # pred_contribs=True returns exact C++ TreeSHAP values + bias in the last column
    contribs = booster.predict(dmatrix, pred_contribs=True)[0]
    raw_shap = contribs[:-1].astype(float)
    raw_base = float(contribs[-1])
    raw_margin = float(booster.predict(dmatrix, output_margin=True)[0])
    raw_prob = sigmoid(raw_margin)

    # Apply Platt scaling cleanly in log-odds space
    cal_shap = raw_shap * float(platt_coef)
    cal_base = raw_base * float(platt_coef) + float(platt_intercept)
    cal_margin = raw_margin * float(platt_coef) + float(platt_intercept)
    cal_prob = sigmoid(cal_margin)

    additivity_error = abs((cal_base + float(np.sum(cal_shap))) - cal_margin)
    max_abs = max(float(np.max(np.abs(cal_shap))), 1e-6)

    items: list[dict[str, Any]] = []
    values_row = feature_df.iloc[0]
    for name, shap_val, raw_val in zip(feature_names, cal_shap, raw_shap, strict=True):
        feat_val = float(values_row[name])
        if abs(shap_val) < 1e-5:
            continue
        direction = "increases_risk" if shap_val > 0 else "reduces_risk"
        # Approximate standalone probability delta from calibrated baseline for intuition
        approx_pp = (sigmoid(cal_base + shap_val) - sigmoid(cal_base)) * 100.0
        items.append(
            {
                "feature": name,
                "label": FEATURE_LABELS.get(name, name.replace("_", " ").title()),
                "value": round(feat_val, 4),
                "display_value": _format_feature_value(name, feat_val),
                "shap_value": round(float(shap_val), 4),
                "raw_shap_value": round(float(raw_val), 4),
                "abs_shap": round(abs(float(shap_val)), 4),
                "bar_pct": round(min(100.0, abs(float(shap_val)) / max_abs * 100.0), 1),
                "direction": direction,
                "approx_pp_vs_base": round(approx_pp, 2),
            }
        )

    items.sort(key=lambda x: x["abs_shap"], reverse=True)
    top_contributions = items[:top_k]

    risk_drivers = [i for i in items if i["shap_value"] > 0][:5]
    protective_drivers = [i for i in items if i["shap_value"] < 0][:5]

    narratives: list[str] = []
    for d in risk_drivers[:3]:
        narratives.append(
            f"{d['label']} ({d['display_value']}) pushed default risk UP (SHAP +{d['shap_value']:.3f} log-odds)."
        )
    for d in protective_drivers[:3]:
        narratives.append(
            f"{d['label']} ({d['display_value']}) helped REDUCE default risk (SHAP {d['shap_value']:.3f} log-odds)."
        )

    return {
        "method": "Exact TreeSHAP (XGBoost native pred_contribs, Platt log-odds calibrated)",
        "base_logit": round(cal_base, 4),
        "base_probability_pct": round(sigmoid(cal_base) * 100.0, 2),
        "final_logit": round(cal_margin, 4),
        "raw_probability_pct": round(raw_prob * 100.0, 2),
        "final_probability_pct": round(cal_prob * 100.0, 2),
        "calibrated_pd": round(cal_prob, 6),
        "additivity_error": float(f"{additivity_error:.2e}"),
        "top_contributions": top_contributions,
        "risk_drivers": risk_drivers,
        "protective_drivers": protective_drivers,
        "narratives": narratives,
    }
