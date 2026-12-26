"""Basel-style Expected Loss (EL = PD x LGD x EAD) and Risk-Based Pricing engine."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ml.config import (
    BASE_FUNDING_RATE,
    COLLATERAL_APR_DISCOUNT,
    LGD_SECURED,
    LGD_UNSECURED,
    LIQUIDITY_APR_DISCOUNT,
    MAX_APR,
    MIN_APR,
    OPEX_SPREAD,
)


def compute_expected_loss_and_pricing(
    application: Mapping[str, Any],
    pd_score: float,
    ead: float,
    savings_months: float,
) -> dict[str, Any]:
    """Compute LGD, EAD, Expected Loss (INR & %), and individualized risk-adjusted APR."""
    pd_clamped = max(0.0, min(1.0, float(pd_score)))
    has_collateral = int(application.get("collateral", 0)) == 1
    home_ownership = str(application.get("home_ownership", "RENT")).upper()

    # Loss Given Default (LGD) adjusted by collateral & home equity stability
    base_lgd = LGD_SECURED if has_collateral else LGD_UNSECURED
    home_adj = -0.05 if home_ownership == "OWN" else (-0.02 if home_ownership == "MORTGAGE" else 0.0)
    lgd = max(0.15, min(0.65, base_lgd + home_adj))

    exposure = max(0.0, float(ead))
    expected_loss = pd_clamped * lgd * exposure
    el_rate = pd_clamped * lgd  # annualized credit cost share (decimal)

    # Risk-based pricing decomposition
    risk_spread = el_rate * 0.65  # maps expected credit loss into annual margin
    collateral_disc = COLLATERAL_APR_DISCOUNT if has_collateral else 0.0
    liquidity_disc = LIQUIDITY_APR_DISCOUNT if savings_months >= 6.0 else 0.0

    raw_apr = BASE_FUNDING_RATE + OPEX_SPREAD + risk_spread - collateral_disc - liquidity_disc
    offered_apr = max(MIN_APR, min(MAX_APR, raw_apr))

    return {
        "pd": round(pd_clamped, 4),
        "lgd": round(lgd, 4),
        "lgd_pct": round(lgd * 100.0, 1),
        "ead": round(exposure, 2),
        "expected_loss": round(expected_loss, 2),
        "el_rate_pct": round(el_rate * 100.0, 2),
        "offered_apr": round(offered_apr, 4),
        "offered_apr_pct": round(offered_apr * 100.0, 2),
        "pricing_breakdown": {
            "funding_rate_pct": round(BASE_FUNDING_RATE * 100.0, 2),
            "opex_spread_pct": round(OPEX_SPREAD * 100.0, 2),
            "risk_spread_pct": round(risk_spread * 100.0, 2),
            "collateral_discount_pct": round(collateral_disc * 100.0, 2),
            "liquidity_discount_pct": round(liquidity_disc * 100.0, 2),
        },
    }
