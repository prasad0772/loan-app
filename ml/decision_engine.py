"""Deterministic, auditable credit underwriting decision engine."""

from collections.abc import Mapping
from typing import Any

from ml.config import (
    ADVERSE_ACTION_CODES,
    BASE_INTEREST_RATE,
    CAUTION_FOIR_LIMIT,
    CONSERVATIVE_ANNUAL_HIKE_RATE,
    PROJECTION_HORIZON_YEARS,
    RISK_LOW_MAX,
    RISK_MEDIUM_MAX,
    RISK_REJECT_THRESHOLD,
    SAFE_FOIR_LIMIT,
)
from ml.finance import (
    build_amortization_summary,
    build_tenure_sensitivity,
    calculate_loan_amount,
    calculate_max_allowed_tenure,
    calculate_remaining_work_years,
    calculate_repayment_months,
    calculate_required_emi,
    conservative_projected_annual_income,
)
from ml.pricing import compute_expected_loss_and_pricing


def extract_adverse_action_codes(
    explanation: Mapping[str, Any] | None,
    foir_ratio: float,
    full_loan_possible: bool,
    limit: int = 4,
) -> list[dict[str, str]]:
    """Map top risk-increasing SHAP drivers (and policy triggers) to standardized AA reason codes."""
    seen: set[str] = set()
    reasons: list[dict[str, str]] = []

    if explanation:
        for driver in explanation.get("risk_drivers", []):
            feat = str(driver.get("feature", ""))
            mapped = ADVERSE_ACTION_CODES.get(feat)
            if mapped and mapped[0] not in seen:
                seen.add(mapped[0])
                reasons.append({"code": mapped[0], "reason": mapped[1], "feature": feat})
            if len(reasons) >= limit:
                return reasons

    if foir_ratio > SAFE_FOIR_LIMIT and "AA-01" not in seen:
        reasons.append({"code": "AA-01", "reason": ADVERSE_ACTION_CODES["foir_ratio"][1], "feature": "foir_ratio"})
    if not full_loan_possible and len(reasons) < limit and "AA-15" not in seen:
        reasons.append(
            {
                "code": "AA-15",
                "reason": "Proposed EMI insufficient to amortize requested principal within allowed tenure",
                "feature": "emi_to_loan_ratio",
            }
        )
    if not reasons:
        reasons.append(
            {
                "code": "AA-99",
                "reason": "Overall estimated default probability exceeds policy acceptance threshold",
                "feature": "risk_probability",
            }
        )
    return reasons[:limit]


def classify_risk_tier(pd_score: float) -> str:
    """Map calibrated probability of default to a consistent policy risk tier."""
    if pd_score < RISK_LOW_MAX:
        return "Low"
    if pd_score < RISK_MEDIUM_MAX:
        return "Medium"
    if pd_score < RISK_REJECT_THRESHOLD:
        return "High"
    return "Very High"


def _build_policy_notes(
    application: Mapping[str, Any],
    pd_score: float,
    category: str,
    foir_ratio: float,
    dti_ratio: float,
    full_loan_possible: bool,
    emi_capped_by_foir: bool,
    tenure_needed: int | None,
    max_allowed_tenure: int,
    savings_months: float,
    ml_predicted_emi: float,
    decision: str,
) -> list[str]:
    notes: list[str] = []

    if pd_score >= RISK_REJECT_THRESHOLD:
        notes.append(
            f"Calibrated default probability ({pd_score * 100:.1f}%) exceeds the maximum policy cutoff "
            f"({RISK_REJECT_THRESHOLD * 100:.0f}%), resulting in an automatic decline."
        )
    elif pd_score >= RISK_MEDIUM_MAX:
        notes.append(f"Risk tier is {category} ({pd_score * 100:.1f}% PD); manual credit-officer review is required.")
    elif pd_score >= RISK_LOW_MAX:
        notes.append(f"Risk tier is {category} ({pd_score * 100:.1f}% PD); cautious approval conditions apply.")
    else:
        notes.append(f"Risk tier is {category} ({pd_score * 100:.1f}% PD), well within automated approval limits.")

    if foir_ratio > CAUTION_FOIR_LIMIT:
        notes.append(
            f"Total FOIR ({foir_ratio * 100:.1f}% of monthly income) exceeds the {CAUTION_FOIR_LIMIT * 100:.0f}% "
            f"caution ceiling across existing debt, existing loan EMI, and proposed EMI."
        )
    elif foir_ratio > SAFE_FOIR_LIMIT:
        notes.append(
            f"Total FOIR ({foir_ratio * 100:.1f}%) sits above the {SAFE_FOIR_LIMIT * 100:.0f}% standard banking limit."
        )
    else:
        notes.append(f"Total FOIR ({foir_ratio * 100:.1f}%) stays within the {SAFE_FOIR_LIMIT * 100:.0f}% safe limit.")

    if emi_capped_by_foir:
        notes.append(
            "Proposed EMI was capped to your current FOIR-safe monthly capacity; safe EMI is never inflated "
            "with multi-decade salary growth assumptions."
        )

    if not full_loan_possible:
        if tenure_needed is None:
            notes.append(
                "Considered EMI does not cover the monthly interest on the requested loan at the baseline "
                f"{BASE_INTEREST_RATE * 100:.1f}% p.a. rate."
            )
        else:
            notes.append(
                f"Full repayment requires {tenure_needed} months, exceeding the maximum allowed tenure of "
                f"{max_allowed_tenure} months."
            )

    if savings_months >= 6.0:
        notes.append(
            f"Healthy liquid buffer: savings cover approximately {savings_months:.1f} months of total obligations."
        )
    elif savings_months < 2.0:
        notes.append(f"Thin liquid buffer: savings cover only {savings_months:.1f} months of total obligations.")

    if application["collateral"] == 1:
        notes.append("Offered collateral improves security and mitigates Loss Given Default (LGD).")

    if application["has_existing_loan"] == 1:
        rem_months = int(application["existing_loan_tenure"])
        if rem_months <= 12:
            notes.append(f"Existing loan matures in {rem_months} months; near-term cash flow will ease once closed.")
        else:
            notes.append(
                f"Existing loan EMI (remaining tenure: {rem_months} months) is included in pre-loan DTI "
                f"({dti_ratio * 100:.1f}%) and FOIR."
            )

    if ml_predicted_emi > 0 and decision != "Rejected":
        notes.append(
            f"Leak-free ML benchmark estimates a risk-adjusted affordable EMI near ₹ {ml_predicted_emi:,.0f}/month."
        )

    return notes


def evaluate_application(
    application: Mapping[str, Any],
    calibrated_pd: float,
    ml_predicted_emi: float,
    pd_interval: Mapping[str, float] | None = None,
    emi_interval: Mapping[str, float] | None = None,
    explanation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run consistent FOIR, tenure, pricing (EL/APR), conformal, and decisioning policy rules."""
    pd_score = max(0.0, min(1.0, float(calibrated_pd)))
    category = classify_risk_tier(pd_score)

    loan_amnt = float(application["loan_amnt"])
    user_emi = float(application["installment"])
    annual_inc = float(application["annual_inc"])
    monthly_debt = float(application["monthly_debt"])
    existing_emi = float(application["existing_loan_emi"])
    savings = float(application["savings"])
    emp_length = float(application["emp_length"])

    monthly_income = annual_inc / 12.0
    total_existing_obligations = monthly_debt + existing_emi
    dti_ratio = total_existing_obligations / max(monthly_income, 1.0)
    foir_ratio = (total_existing_obligations + user_emi) / max(monthly_income, 1.0)
    savings_months = savings / max(total_existing_obligations + user_emi, 1000.0)

    remaining_work_years = calculate_remaining_work_years(emp_length)
    max_allowed_tenure = calculate_max_allowed_tenure(emp_length)

    # Conservative capped projection (informational context only — never inflates safe EMI)
    projected_annual_inc = conservative_projected_annual_income(annual_inc, remaining_work_years)
    projected_monthly_inc = projected_annual_inc / 12.0

    # Safe EMI capacity grounded strictly in CURRENT monthly income (Indian FOIR standard)
    safe_emi_capacity = max(0.0, SAFE_FOIR_LIMIT * monthly_income - total_existing_obligations)
    emi_considered = min(user_emi, safe_emi_capacity)
    emi_capped_by_foir = user_emi > safe_emi_capacity + 1e-6

    required_emi = calculate_required_emi(loan_amnt, BASE_INTEREST_RATE, max_allowed_tenure)
    emi_shortfall_user = max(0.0, required_emi - user_emi)
    emi_shortfall_capacity = max(0.0, required_emi - emi_considered)

    tenure_needed = calculate_repayment_months(loan_amnt, emi_considered, BASE_INTEREST_RATE)
    full_loan_possible = tenure_needed is not None and tenure_needed <= max_allowed_tenure

    max_loan_from_capacity = min(
        loan_amnt,
        calculate_loan_amount(emi_considered, BASE_INTEREST_RATE, max_allowed_tenure),
    )

    if full_loan_possible:
        eligible_loan = loan_amnt
    else:
        eligible_loan = max_loan_from_capacity

    eligible_pct = (eligible_loan / loan_amnt * 100.0) if loan_amnt > 0 else 0.0

    # Final underwriting decision matrix (single source of truth)
    if pd_score >= RISK_REJECT_THRESHOLD or emi_considered <= 0:
        decision = "Rejected"
        decision_tone = "rejected"
    elif full_loan_possible:
        if pd_score < RISK_LOW_MAX and foir_ratio <= SAFE_FOIR_LIMIT:
            decision = "Approved"
            decision_tone = "approved"
        elif pd_score < RISK_MEDIUM_MAX and foir_ratio <= CAUTION_FOIR_LIMIT:
            if application["collateral"] == 1:
                decision = "Secured Approval"
                decision_tone = "approved"
            else:
                decision = "Approved with Conditions"
                decision_tone = "review"
        else:
            if application["collateral"] == 1:
                decision = "Secured Manual Review"
                decision_tone = "review"
            else:
                decision = "Manual Review Required"
                decision_tone = "review"
    else:
        if eligible_pct >= 50.0 and pd_score < RISK_MEDIUM_MAX:
            decision = "Partially Approved"
            decision_tone = "review"
        elif eligible_pct >= 25.0:
            decision = "Manual Review Required"
            decision_tone = "review"
        else:
            decision = "Rejected"
            decision_tone = "rejected"

    # Enforce strict consistency invariant: Rejected never recommends a positive loan amount
    if decision == "Rejected":
        recommended_loan = 0.0
        loan_lower = 0.0
        loan_upper = 0.0
        approval_percentage = 0.0
        final_tenure = 0
    else:
        recommended_loan = round(eligible_loan, 2)
        loan_lower = round(recommended_loan * 0.90, 2)
        loan_upper = round(min(recommended_loan * 1.10, loan_amnt), 2)
        approval_percentage = round(eligible_pct, 1)
        computed_tenure = calculate_repayment_months(recommended_loan, emi_considered, BASE_INTEREST_RATE)
        final_tenure = computed_tenure if computed_tenure is not None else max_allowed_tenure

    # Safe range based strictly on current FOIR capacity (for comparison)
    safe_recommended_loan = round(max_loan_from_capacity, 2) if decision != "Rejected" else 0.0
    safe_percentage = round((safe_recommended_loan / loan_amnt * 100.0) if loan_amnt > 0 else 0.0, 1)

    amortization = build_amortization_summary(recommended_loan, BASE_INTEREST_RATE, final_tenure)
    tenure_sensitivity = build_tenure_sensitivity(loan_amnt, BASE_INTEREST_RATE, max_allowed_tenure, safe_emi_capacity)

    # Basel-style Expected Loss (EL = PD x LGD x EAD) & individualized risk-based pricing
    ead_basis = recommended_loan if recommended_loan > 0 else loan_amnt
    pricing = compute_expected_loss_and_pricing(application, pd_score, ead_basis, savings_months)
    if decision == "Rejected":
        # Show diagnostic expected loss on requested exposure while marking approved EL as 0
        pricing["approved_expected_loss"] = 0.0
    else:
        pricing["approved_expected_loss"] = pricing["expected_loss"]

    adverse_action_codes = (
        extract_adverse_action_codes(explanation, foir_ratio, full_loan_possible) if decision != "Approved" else []
    )

    pd_low_pct = round(pd_interval["pd_low_pct"], 2) if pd_interval else round(max(0.0, pd_score - 0.05) * 100.0, 2)
    pd_high_pct = round(pd_interval["pd_high_pct"], 2) if pd_interval else round(min(1.0, pd_score + 0.05) * 100.0, 2)
    emi_low = round(emi_interval["emi_low"], 2) if emi_interval else round(max(0.0, ml_predicted_emi * 0.85), 2)
    emi_high = round(emi_interval["emi_high"], 2) if emi_interval else round(ml_predicted_emi * 1.15, 2)

    policy_notes = _build_policy_notes(
        application=application,
        pd_score=pd_score,
        category=category,
        foir_ratio=foir_ratio,
        dti_ratio=dti_ratio,
        full_loan_possible=full_loan_possible,
        emi_capped_by_foir=emi_capped_by_foir,
        tenure_needed=tenure_needed,
        max_allowed_tenure=max_allowed_tenure,
        savings_months=savings_months,
        ml_predicted_emi=ml_predicted_emi,
        decision=decision,
    )

    return {
        "decision": decision,
        "decision_tone": decision_tone,
        "risk_probability": round(pd_score, 4),
        "risk_pct": round(pd_score * 100.0, 2),
        "pd_low_pct": pd_low_pct,
        "pd_high_pct": pd_high_pct,
        "risk_category": category,
        "base_interest_rate_pct": round(BASE_INTEREST_RATE * 100.0, 2),
        "indicative_apr_pct": pricing["offered_apr_pct"],
        "offered_apr_pct": pricing["offered_apr_pct"],
        "lgd": pricing["lgd"],
        "lgd_pct": pricing["lgd_pct"],
        "ead": pricing["ead"],
        "expected_loss": pricing["approved_expected_loss"],
        "diagnostic_expected_loss": pricing["expected_loss"],
        "el_rate_pct": pricing["el_rate_pct"],
        "pricing_breakdown": pricing["pricing_breakdown"],
        "adverse_action_codes": adverse_action_codes,
        "requested_loan": round(loan_amnt, 2),
        "recommended_loan": recommended_loan,
        "loan_lower": loan_lower,
        "loan_upper": loan_upper,
        "approval_percentage": approval_percentage,
        "safe_recommended_loan": safe_recommended_loan,
        "safe_percentage": safe_percentage,
        "user_emi": round(user_emi, 2),
        "safe_emi_capacity": round(safe_emi_capacity, 2),
        "emi_considered": round(emi_considered, 2),
        "emi_capped_by_foir": emi_capped_by_foir,
        "ml_predicted_emi": round(max(0.0, float(ml_predicted_emi)), 2),
        "ml_emi_low": emi_low,
        "ml_emi_high": emi_high,
        "required_emi": round(required_emi, 2),
        "emi_shortfall_user": round(emi_shortfall_user, 2),
        "emi_shortfall_capacity": round(emi_shortfall_capacity, 2),
        "monthly_income": round(monthly_income, 2),
        "total_existing_obligations": round(total_existing_obligations, 2),
        "dti_pct": round(dti_ratio * 100.0, 1),
        "foir_pct": round(foir_ratio * 100.0, 1),
        "safe_foir_limit_pct": round(SAFE_FOIR_LIMIT * 100.0, 1),
        "caution_foir_limit_pct": round(CAUTION_FOIR_LIMIT * 100.0, 1),
        "savings_months": round(savings_months, 1),
        "emp_length": round(emp_length, 1),
        "remaining_work_years": round(remaining_work_years, 1),
        "max_allowed_tenure": max_allowed_tenure,
        "tenure_needed": tenure_needed,
        "final_tenure": final_tenure,
        "full_loan_possible": full_loan_possible,
        "projected_hike_rate_pct": round(CONSERVATIVE_ANNUAL_HIKE_RATE * 100.0, 1),
        "projection_horizon_years": PROJECTION_HORIZON_YEARS,
        "avg_projected_annual_income": round(projected_annual_inc, 2),
        "avg_projected_monthly_income": round(projected_monthly_inc, 2),
        "amortization": amortization,
        "tenure_sensitivity": tenure_sensitivity,
        "policy_notes": policy_notes,
    }
