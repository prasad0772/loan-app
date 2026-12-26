"""Pure financial math helpers for EMI, tenure, FOIR, amortization, and sensitivity."""

import math
from typing import Any

from ml.config import (
    AVERAGE_CAREER_YEARS,
    BASE_INTEREST_RATE,
    CONSERVATIVE_ANNUAL_HIKE_RATE,
    MAX_TENURE_MONTHS,
    MIN_TENURE_MONTHS,
    PROJECTION_HORIZON_YEARS,
)


def calculate_required_emi(
    loan_amount: float,
    annual_rate: float = BASE_INTEREST_RATE,
    months: int = 120,
) -> float:
    """Compute monthly reducing-balance EMI for a given principal, annual rate, and tenure."""
    if loan_amount <= 0 or months <= 0:
        return 0.0

    r = annual_rate / 12.0
    if r <= 0:
        return loan_amount / months

    factor = (1.0 + r) ** months
    return loan_amount * r * factor / (factor - 1.0)


def calculate_loan_amount(
    emi: float,
    annual_rate: float = BASE_INTEREST_RATE,
    months: int = 120,
) -> float:
    """Compute maximum principal repayable with a fixed monthly EMI and tenure."""
    if emi <= 0 or months <= 0:
        return 0.0

    r = annual_rate / 12.0
    if r <= 0:
        return emi * months

    return emi * (1.0 - (1.0 + r) ** (-months)) / r


def calculate_repayment_months(
    loan_amount: float,
    emi: float,
    annual_rate: float = BASE_INTEREST_RATE,
) -> int | None:
    """Return integer months required to amortize loan_amount at emi, or None if infeasible."""
    if loan_amount <= 0 or emi <= 0:
        return None

    r = annual_rate / 12.0
    if r <= 0:
        return math.ceil(loan_amount / emi)

    monthly_interest = loan_amount * r
    if emi <= monthly_interest:
        return None

    ratio = 1.0 - (loan_amount * r / emi)
    if ratio <= 0:
        return None

    months = -math.log(ratio) / math.log(1.0 + r)
    return math.ceil(months)


def calculate_remaining_work_years(emp_length: float) -> float:
    """Estimate remaining productive career years bounded to at least 1 year."""
    remaining = float(AVERAGE_CAREER_YEARS) - float(emp_length)
    return max(1.0, remaining)


def calculate_max_allowed_tenure(emp_length: float) -> int:
    """Maximum permissible loan tenure in months, capped by career span and policy ceiling."""
    remaining_years = calculate_remaining_work_years(emp_length)
    raw_months = int(round(remaining_years * 12))
    return max(MIN_TENURE_MONTHS, min(raw_months, MAX_TENURE_MONTHS))


def conservative_projected_annual_income(
    annual_income: float,
    years: float,
    hike_rate: float = CONSERVATIVE_ANNUAL_HIKE_RATE,
    horizon_cap: int = PROJECTION_HORIZON_YEARS,
) -> float:
    """Average projected annual income using a conservative capped horizon (informational only).

    Capping the horizon at 5 years with 5% annual growth prevents unrealistic multi-decade
    compounding (e.g., 4.42x current income over 33 years at 8%).
    """
    effective_years = max(1, min(int(math.ceil(years)), horizon_cap))
    total = sum(annual_income * ((1.0 + hike_rate) ** y) for y in range(effective_years))
    return total / effective_years


def build_amortization_summary(
    principal: float,
    annual_rate: float,
    months: int,
) -> dict[str, Any]:
    """Generate a yearly reducing-balance amortization summary for tables and charts."""
    if principal <= 0 or months <= 0:
        return {
            "emi": 0.0,
            "months": 0,
            "total_interest": 0.0,
            "total_payable": 0.0,
            "interest_share_pct": 0.0,
            "schedule": [],
        }

    emi = calculate_required_emi(principal, annual_rate, months)
    monthly_rate = annual_rate / 12.0
    balance = principal
    total_interest = 0.0
    schedule: list[dict[str, float | int]] = []

    year_principal = 0.0
    year_interest = 0.0

    for month in range(1, months + 1):
        interest_payment = balance * monthly_rate
        principal_payment = min(balance, emi - interest_payment)
        if principal_payment < 0:
            principal_payment = 0.0
        balance = max(0.0, balance - principal_payment)

        year_principal += principal_payment
        year_interest += interest_payment
        total_interest += interest_payment

        if month % 12 == 0 or month == months:
            year_index = math.ceil(month / 12)
            schedule.append(
                {
                    "year": year_index,
                    "months_elapsed": month,
                    "principal_paid": round(year_principal, 2),
                    "interest_paid": round(year_interest, 2),
                    "ending_balance": round(balance, 2),
                }
            )
            year_principal = 0.0
            year_interest = 0.0

    total_payable = principal + total_interest
    interest_share_pct = (total_interest / total_payable * 100.0) if total_payable > 0 else 0.0

    return {
        "emi": round(emi, 2),
        "months": months,
        "total_interest": round(total_interest, 2),
        "total_payable": round(total_payable, 2),
        "interest_share_pct": round(interest_share_pct, 1),
        "schedule": schedule,
    }


def build_tenure_sensitivity(
    principal: float,
    annual_rate: float,
    max_allowed_tenure: int,
    safe_emi_capacity: float,
) -> list[dict[str, Any]]:
    """Compute EMI and total interest across standard tenures up to max_allowed_tenure."""
    candidates = [12, 24, 36, 48, 60, 84, 120, 180, 240]
    tenures = sorted({t for t in candidates if t <= max_allowed_tenure} | {max_allowed_tenure})
    rows: list[dict[str, Any]] = []
    for tenure in tenures:
        emi = calculate_required_emi(principal, annual_rate, tenure)
        total_payable = emi * tenure
        total_interest = max(0.0, total_payable - principal)
        rows.append(
            {
                "tenure_months": tenure,
                "emi": round(emi, 2),
                "total_interest": round(total_interest, 2),
                "total_payable": round(total_payable, 2),
                "within_safe_capacity": emi <= safe_emi_capacity + 1e-6,
            }
        )
    return rows
