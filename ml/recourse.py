"""Actionable counterfactual recourse over strictly mutable borrower features."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from ml.config import BASE_INTEREST_RATE
from ml.features import format_inr
from ml.finance import calculate_max_allowed_tenure, calculate_required_emi

# Mutable features permitted for recourse (never alter past delinquencies, pub_rec, emp_length, income)
IMMUTABLE_FEATURES = ("delinq_2yrs", "pub_rec", "emp_length", "total_acc", "annual_inc")


def _evaluate_candidate(
    candidate: dict[str, Any],
    scorer_fn: Callable[[dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    res, _ = scorer_fn(candidate)
    return res


def generate_counterfactual_recourse(
    application: Mapping[str, Any],
    baseline_result: Mapping[str, Any],
    scorer_fn: Callable[[dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]],
    max_suggestions: int = 3,
) -> list[dict[str, Any]]:
    """Find minimal, realistic, mutable-only adjustments that improve PD or flip decision.

    Returns up to `max_suggestions` ranked counterfactual options verified end-to-end
    through both the ML classifier and deterministic FOIR decision engine.
    """
    if baseline_result.get("decision") == "Approved":
        return []

    base_app = dict(application)
    base_pd = float(baseline_result["risk_pct"])
    base_loan = float(base_app["loan_amnt"])
    base_emi = float(base_app["installment"])
    base_sav = float(base_app["savings"])
    base_util = float(base_app["revol_util"])
    base_col = int(base_app["collateral"])
    has_existing = int(base_app["has_existing_loan"]) == 1
    max_tenure = calculate_max_allowed_tenure(float(base_app["emp_length"]))

    proposals: list[tuple[str, dict[str, Any], list[str]]] = []

    # 1. Pledge collateral (if currently unsecured)
    if base_col == 0:
        c = dict(base_app)
        c["collateral"] = 1
        proposals.append(("Add Collateral", c, ["Provide qualifying collateral (Secured loan)"]))

    # 2. Reduce credit utilization to healthier band
    for target_util in (45.0, 30.0, 20.0):
        if base_util > target_util + 5.0:
            c = dict(base_app)
            c["revol_util"] = target_util
            proposals.append(
                (
                    f"Lower Credit Utilization to {target_util:.0f}%",
                    c,
                    [f"Reduce revolving utilization from {base_util:.0f}% → {target_util:.0f}%"],
                )
            )
            break

    # 3. Reduce requested loan amount & align EMI over allowed tenure
    for scale in (0.75, 0.55):
        new_loan = round(max(10_000.0, base_loan * scale), -3)
        if new_loan < base_loan - 10_000.0:
            c = dict(base_app)
            c["loan_amnt"] = new_loan
            target_emi = calculate_required_emi(new_loan, BASE_INTEREST_RATE, min(max_tenure, 84))
            c["installment"] = round(min(base_emi, max(500.0, target_emi)), 0)
            proposals.append(
                (
                    f"Reduce Loan to {format_inr(new_loan)}",
                    c,
                    [
                        f"Lower requested loan from {format_inr(base_loan)} → {format_inr(new_loan)}",
                        f"Adjust proposed EMI to {format_inr(c['installment'])}/mo",
                    ],
                )
            )

    # 4. Build liquid savings reserve (cover ~6 months obligations or +50% loan buffer)
    monthly_oblig = float(base_app["monthly_debt"]) + float(base_app["existing_loan_emi"]) + base_emi
    target_sav = round(max(base_sav + 100_000.0, monthly_oblig * 6.0), -3)
    if target_sav > base_sav + 25_000.0 and target_sav <= 50_000_000.0:
        c = dict(base_app)
        c["savings"] = target_sav
        proposals.append(
            (
                f"Increase Liquid Savings to {format_inr(target_sav)}",
                c,
                [f"Build savings buffer by {format_inr(target_sav - base_sav)} (to {format_inr(target_sav)})"],
            )
        )

    # 5. Pay off existing active loan before applying
    if has_existing:
        c = dict(base_app)
        rem = float(base_app["existing_loan_remaining"])
        c["has_existing_loan"] = 0
        c["existing_loan_amount"] = 0.0
        c["existing_loan_remaining"] = 0.0
        c["existing_loan_emi"] = 0.0
        c["existing_loan_tenure"] = 0.0
        proposals.append(
            (
                "Close Existing Loan First",
                c,
                [
                    f"Clear existing loan balance ({format_inr(rem)}) to free up {format_inr(base_app['existing_loan_emi'])}/mo EMI"
                ],
            )
        )

    # 6. Combined realistic package (Collateral + 70% loan + 30% utilization + savings boost)
    combo = dict(base_app)
    combo_changes: list[str] = []
    if base_col == 0:
        combo["collateral"] = 1
        combo_changes.append("Add qualifying collateral")
    if base_loan > 50_000.0:
        new_loan = round(max(25_000.0, base_loan * 0.70), -3)
        combo["loan_amnt"] = new_loan
        combo["installment"] = round(
            max(500.0, min(base_emi, calculate_required_emi(new_loan, BASE_INTEREST_RATE, min(max_tenure, 84)))), 0
        )
        combo_changes.append(f"Lower loan to {format_inr(new_loan)} (EMI {format_inr(combo['installment'])})")
    if base_util > 35.0:
        combo["revol_util"] = 30.0
        combo_changes.append(f"Bring credit utilization down to 30% (from {base_util:.0f}%)")
    if combo["savings"] < monthly_oblig * 5.0:
        new_sav = round(min(50_000_000.0, monthly_oblig * 5.0), -3)
        combo_changes.append(f"Increase savings to {format_inr(new_sav)}")
        combo["savings"] = new_sav
    if combo_changes:
        proposals.append(("Combined Approval Package", combo, combo_changes))

    evaluated: list[dict[str, Any]] = []
    for title, cand, changes in proposals:
        res = _evaluate_candidate(cand, scorer_fn)
        new_pd = float(res["risk_pct"])
        pd_delta = round(new_pd - base_pd, 2)
        improved_decision = res["decision_tone"] == "approved" or (
            baseline_result.get("decision_tone") == "rejected" and res["decision_tone"] == "review"
        )
        if pd_delta < -0.5 or improved_decision:
            evaluated.append(
                {
                    "title": title,
                    "changes": changes,
                    "new_decision": res["decision"],
                    "new_decision_tone": res["decision_tone"],
                    "new_pd_pct": round(new_pd, 2),
                    "pd_delta_pct": pd_delta,
                    "new_foir_pct": res["foir_pct"],
                    "new_recommended_loan": res["recommended_loan"],
                    "flips_to_approved": res["decision_tone"] == "approved",
                    "scenario_overrides": {
                        "loan_amnt": cand["loan_amnt"],
                        "installment": cand["installment"],
                        "savings": cand["savings"],
                        "revol_util": cand["revol_util"],
                        "collateral": cand["collateral"],
                    },
                }
            )

    # Prefer paths that achieve Approved, then largest PD reduction
    evaluated.sort(key=lambda r: (0 if r["flips_to_approved"] else 1, r["new_pd_pct"]))
    return evaluated[:max_suggestions]
