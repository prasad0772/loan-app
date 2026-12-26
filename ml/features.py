"""Single-source-of-truth validation and feature engineering for training and serving."""

import math
import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ml.config import (
    AFFORDABLE_EMI_FEATURES,
    AVERAGE_CAREER_YEARS,
    DEFAULT_MODEL_FEATURES,
    FIELD_BOUNDS,
    HOME_OWNERSHIP_CATEGORIES,
    PURPOSE_CATEGORIES,
)
from ml.finance import calculate_remaining_work_years

PAN_REGEX = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")


class ValidationError(ValueError):
    """Raised when applicant input fails schema, type, or domain validation."""

    def __init__(self, message: str, field: str | None = None):
        super().__init__(message)
        self.field = field
        self.message = message


def validate_pan(raw_pan: Any) -> str:
    """Normalize and validate an Indian Permanent Account Number (PAN)."""
    if raw_pan is None:
        raise ValidationError("Please enter a PAN number.", field="pan")
    pan = str(raw_pan).strip().upper()
    if not pan:
        raise ValidationError("Please enter a PAN number.", field="pan")
    if not PAN_REGEX.match(pan):
        raise ValidationError(
            "Invalid PAN format. Expected 10 characters like ABCDE1234F.",
            field="pan",
        )
    return pan


def _parse_finite_float(
    raw: Mapping[str, Any],
    field: str,
    label: str,
    default: float | None = None,
    required: bool = True,
) -> float:
    value = raw.get(field)
    if value is None or (isinstance(value, str) and value.strip() == ""):
        if default is not None:
            return float(default)
        if required:
            raise ValidationError(f"{label} is required.", field=field)
        return 0.0

    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{label} must be a valid number.", field=field) from exc

    if not math.isfinite(parsed):
        raise ValidationError(f"{label} must be a finite numeric value.", field=field)

    low, high = FIELD_BOUNDS[field]
    if parsed < low or parsed > high:
        raise ValidationError(
            f"{label} must be between {format_inr(low) if low >= 1000 or high >= 10000 else int(low)} "
            f"and {format_inr(high) if high >= 10000 else int(high)}.",
            field=field,
        )
    return parsed


def _parse_int_flag(raw: Mapping[str, Any], field: str, label: str) -> int:
    value = raw.get(field)
    if value is None or (isinstance(value, str) and value.strip() == ""):
        raise ValidationError(f"Please select an option for {label}.", field=field)
    if isinstance(value, bool):
        return int(value)
    text = str(value).strip().lower()
    if text in {"1", "yes", "true"}:
        return 1
    if text in {"0", "no", "false"}:
        return 0
    raise ValidationError(f"{label} must be Yes (1) or No (0).", field=field)


def _parse_category(
    raw: Mapping[str, Any],
    field: str,
    label: str,
    allowed: tuple[str, ...],
    default: str | None = None,
) -> str:
    value = raw.get(field)
    if value is None or str(value).strip() == "":
        if default is not None:
            return default
        raise ValidationError(f"Please select {label}.", field=field)
    normalized = str(value).strip()
    if field == "home_ownership":
        normalized = normalized.upper()
    else:
        normalized = normalized.lower()
    if normalized not in allowed:
        raise ValidationError(
            f"{label} must be one of: {', '.join(allowed)}.",
            field=field,
        )
    return normalized


def validate_application_input(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize raw form/JSON loan application input."""
    loan_amnt = _parse_finite_float(raw, "loan_amnt", "Requested Loan Amount")
    installment = _parse_finite_float(raw, "installment", "Monthly EMI Capability")
    annual_inc = _parse_finite_float(raw, "annual_inc", "Annual Income")
    monthly_debt = _parse_finite_float(raw, "monthly_debt", "Other Monthly Debt Obligations", default=0.0)
    emp_length = _parse_finite_float(raw, "emp_length", "Employment Experience (Years)")
    savings = _parse_finite_float(raw, "savings", "Liquid Savings", default=0.0)
    collateral = _parse_int_flag(raw, "collateral", "Collateral Available")
    delinq_2yrs = _parse_finite_float(raw, "delinq_2yrs", "Past Delinquencies (2 yrs)", default=0.0)
    pub_rec = _parse_finite_float(raw, "pub_rec", "Public Records", default=0.0)
    revol_util = _parse_finite_float(raw, "revol_util", "Credit Utilization (%)", default=30.0)
    total_acc = _parse_finite_float(raw, "total_acc", "Total Credit Accounts", default=6.0)

    home_ownership = _parse_category(raw, "home_ownership", "Home Ownership", HOME_OWNERSHIP_CATEGORIES, default="RENT")
    purpose = _parse_category(raw, "purpose", "Loan Purpose", PURPOSE_CATEGORIES, default="personal")

    has_existing_raw = raw.get("has_existing_loan", "no")
    has_existing_loan = _parse_int_flag(
        {"has_existing_loan": has_existing_raw}, "has_existing_loan", "Existing Loan Status"
    )

    if has_existing_loan == 1:
        existing_loan_amount = _parse_finite_float(raw, "existing_loan_amount", "Existing Loan Total Amount")
        existing_loan_remaining = _parse_finite_float(raw, "existing_loan_remaining", "Existing Loan Remaining Balance")
        existing_loan_emi = _parse_finite_float(raw, "existing_loan_emi", "Existing Loan Monthly EMI")
        existing_loan_tenure = _parse_finite_float(raw, "existing_loan_tenure", "Existing Loan Tenure Remaining")

        if existing_loan_amount <= 0:
            raise ValidationError("Existing loan total amount must be greater than 0.", field="existing_loan_amount")
        if existing_loan_remaining <= 0:
            raise ValidationError(
                "Existing loan remaining balance must be greater than 0.", field="existing_loan_remaining"
            )
        if existing_loan_remaining > existing_loan_amount:
            raise ValidationError(
                "Existing loan remaining balance cannot exceed the original loan amount.",
                field="existing_loan_remaining",
            )
        if existing_loan_emi <= 0:
            raise ValidationError("Existing loan EMI must be greater than 0.", field="existing_loan_emi")
        if existing_loan_tenure <= 0:
            raise ValidationError(
                "Existing loan remaining tenure must be greater than 0 months.", field="existing_loan_tenure"
            )
    else:
        existing_loan_amount = 0.0
        existing_loan_remaining = 0.0
        existing_loan_emi = 0.0
        existing_loan_tenure = 0.0

    # Cross-field domain consistency checks
    monthly_income = annual_inc / 12.0
    if monthly_debt > monthly_income:
        raise ValidationError(
            "Other monthly debt obligations cannot exceed monthly income.",
            field="monthly_debt",
        )
    if existing_loan_emi > monthly_income:
        raise ValidationError(
            "Existing loan EMI cannot exceed monthly income.",
            field="existing_loan_emi",
        )
    if emp_length > AVERAGE_CAREER_YEARS:
        raise ValidationError(
            f"Employment experience must be between 0 and {AVERAGE_CAREER_YEARS} years.",
            field="emp_length",
        )

    pan_raw = raw.get("pan", "")
    pan = ""
    if pan_raw is not None and str(pan_raw).strip() != "":
        pan = str(pan_raw).strip().upper()
        if not PAN_REGEX.match(pan):
            pan = ""

    return {
        "pan": pan,
        "loan_amnt": loan_amnt,
        "installment": installment,
        "annual_inc": annual_inc,
        "monthly_debt": monthly_debt,
        "emp_length": emp_length,
        "savings": savings,
        "collateral": collateral,
        "delinq_2yrs": float(int(round(delinq_2yrs))),
        "pub_rec": float(int(round(pub_rec))),
        "revol_util": revol_util,
        "total_acc": float(int(round(total_acc))),
        "home_ownership": home_ownership,
        "purpose": purpose,
        "has_existing_loan": has_existing_loan,
        "existing_loan_amount": existing_loan_amount,
        "existing_loan_remaining": existing_loan_remaining,
        "existing_loan_emi": existing_loan_emi,
        "existing_loan_tenure": float(int(round(existing_loan_tenure))),
    }


def engineer_features_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Transform validated raw application rows into the full engineered feature table.

    Used identically by both `train.py` and online inference in `app.py`, guaranteeing
    zero train-serve skew.
    """
    df = df_raw.copy()

    # Numeric coercion and safety
    numeric_cols = (
        "loan_amnt",
        "installment",
        "annual_inc",
        "monthly_debt",
        "emp_length",
        "savings",
        "collateral",
        "delinq_2yrs",
        "pub_rec",
        "revol_util",
        "total_acc",
        "existing_loan_remaining",
        "existing_loan_emi",
        "existing_loan_tenure",
        "has_existing_loan",
    )
    for col in numeric_cols:
        df[col] = df[col].astype(float)

    # One-hot encode categoricals with fixed vocabularies (always sums to 1 per group)
    home_series = df["home_ownership"].astype(str).str.upper()
    for cat in HOME_OWNERSHIP_CATEGORIES:
        df[f"home_ownership_{cat}"] = (home_series == cat).astype(float)

    purpose_series = df["purpose"].astype(str).str.lower()
    for cat in PURPOSE_CATEGORIES:
        df[f"purpose_{cat}"] = (purpose_series == cat).astype(float)

    # Core financial ratios (unambiguous semantics: monthly_debt excludes existing_loan_emi)
    df["monthly_income"] = df["annual_inc"] / 12.0
    df["total_monthly_obligations"] = df["monthly_debt"] + df["existing_loan_emi"]
    safe_monthly_inc = np.maximum(df["monthly_income"], 1.0)
    safe_annual_inc = np.maximum(df["annual_inc"], 1.0)
    safe_loan_amnt = np.maximum(df["loan_amnt"], 1.0)

    df["dti_ratio"] = df["total_monthly_obligations"] / safe_monthly_inc
    df["current_emi_ratio"] = df["installment"] / safe_monthly_inc
    df["foir_ratio"] = (df["total_monthly_obligations"] + df["installment"]) / safe_monthly_inc

    df["loan_to_income"] = df["loan_amnt"] / safe_annual_inc
    df["total_debt_to_income"] = (df["loan_amnt"] + df["existing_loan_remaining"]) / safe_annual_inc
    df["existing_loan_burden"] = df["existing_loan_remaining"] / safe_annual_inc

    df["savings_to_loan"] = np.clip(df["savings"] / safe_loan_amnt, 0.0, 10.0)
    total_with_new_emi = np.maximum(df["total_monthly_obligations"] + df["installment"], 1000.0)
    df["savings_months"] = np.clip(df["savings"] / total_with_new_emi, 0.0, 120.0)

    df["disposable_income"] = df["monthly_income"] - (df["total_monthly_obligations"] + df["installment"])
    df["derogatory_score"] = df["delinq_2yrs"] * 1.5 + df["pub_rec"] * 2.5
    df["emi_to_loan_ratio"] = np.clip((df["installment"] * 12.0) / safe_loan_amnt, 0.0, 5.0)
    df["remaining_work_years"] = df["emp_length"].apply(calculate_remaining_work_years)

    return df


def build_feature_matrix(
    application: Mapping[str, Any],
    feature_names: tuple[str, ...] = DEFAULT_MODEL_FEATURES,
) -> pd.DataFrame:
    """Build a single-row model-ready DataFrame aligned exactly to feature_names."""
    raw_df = pd.DataFrame([dict(application)])
    engineered = engineer_features_dataframe(raw_df)
    missing = [c for c in feature_names if c not in engineered.columns]
    if missing:
        raise ValueError(f"Feature engineering missing columns: {missing}")
    return engineered[list(feature_names)].astype(float)


def build_emi_feature_matrix(application: Mapping[str, Any]) -> pd.DataFrame:
    """Build a leak-free single-row DataFrame for the affordable-EMI regressor."""
    return build_feature_matrix(application, feature_names=AFFORDABLE_EMI_FEATURES)


def format_inr(value: float | int, decimals: int = 0) -> str:
    """Format a numeric value using the Indian numbering system (e.g., ₹ 12,34,567)."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "₹ 0"
    if not math.isfinite(num):
        return "₹ 0"

    negative = num < 0
    num = abs(num)

    if decimals > 0:
        formatted = f"{num:.{decimals}f}"
        int_part, frac_part = formatted.split(".")
        suffix = f".{frac_part}"
    else:
        int_part = str(int(round(num)))
        suffix = ""

    if len(int_part) > 3:
        last_three = int_part[-3:]
        rest = int_part[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        int_part = ",".join(reversed(groups)) + "," + last_three

    sign = "-" if negative else ""
    return f"{sign}₹ {int_part}{suffix}"
