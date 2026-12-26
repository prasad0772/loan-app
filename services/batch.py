"""Vectorized batch CSV underwriting service with top-3 SHAP reason codes."""

from __future__ import annotations

import csv
import io
from typing import Any

import numpy as np
import pandas as pd

from ml.config import FEATURE_LABELS
from ml.decision_engine import evaluate_application
from ml.features import ValidationError, engineer_features_dataframe, validate_application_input
from ml.registry import ModelRegistry
from ml.security import csv_safe_cell
from ml.uncertainty import compute_conformal_pd_interval, compute_emi_interval

MAX_BATCH_ROWS = 500

BATCH_TEMPLATE_COLUMNS = [
    "pan",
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
    "home_ownership",
    "purpose",
    "has_existing_loan",
    "existing_loan_amount",
    "existing_loan_remaining",
    "existing_loan_emi",
    "existing_loan_tenure",
]


def build_template_csv() -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(BATCH_TEMPLATE_COLUMNS)
    writer.writerow(
        [
            "QWERT1357P",
            500000,
            12000,
            1100000,
            8000,
            7,
            350000,
            1,
            0,
            0,
            24,
            9,
            "OWN",
            "home_improvement",
            "no",
            0,
            0,
            0,
            0,
        ]
    )
    writer.writerow(
        [
            "TESTP1111A",
            500000,
            12000,
            300000,
            10000,
            2,
            15000,
            0,
            2,
            2,
            78,
            4,
            "RENT",
            "debt_consolidation",
            "yes",
            250000,
            180000,
            9500,
            24,
        ]
    )
    return buf.getvalue()


def score_batch_csv(csv_text: str, registry: ModelRegistry) -> dict[str, Any]:
    """Validate and score up to 500 CSV rows in bulk, reporting per-row errors gracefully."""
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames:
        raise ValueError("CSV file is empty or missing a header row.")

    valid_rows: list[tuple[int, dict[str, Any]]] = []
    errors: list[dict[str, Any]] = []

    for idx, raw_row in enumerate(reader, start=2):
        if idx - 1 > MAX_BATCH_ROWS:
            errors.append({"row": idx, "error": f"Exceeded maximum batch limit of {MAX_BATCH_ROWS} rows."})
            break
        cleaned = {str(k).strip(): (v.strip() if isinstance(v, str) else v) for k, v in raw_row.items() if k}
        try:
            valid_rows.append((idx, validate_application_input(cleaned)))
        except ValidationError as exc:
            errors.append({"row": idx, "error": exc.message, "field": exc.field})

    if not valid_rows:
        return {
            "rows": [],
            "errors": errors,
            "summary": {
                "total": 0,
                "approved": 0,
                "review": 0,
                "rejected": 0,
                "avg_pd_pct": 0.0,
                "total_expected_loss": 0.0,
            },
            "csv_output": "",
        }

    df_raw = pd.DataFrame([r[1] for r in valid_rows])
    eng = engineer_features_dataframe(df_raw)
    X_clf = eng[list(registry.active.default_features)].astype(float)
    X_emi = eng[list(registry.active.emi_features)].astype(float)

    probs, pred_emis, shap_mat = registry.active.score_batch(X_clf, X_emi)
    feat_names = list(registry.active.default_features)

    scored_rows: list[dict[str, Any]] = []
    for i, (row_num, app_data) in enumerate(valid_rows):
        pd_int = compute_conformal_pd_interval(
            float(probs[i]),
            registry.active.pd_conformal_q,
            mondrian_bins=registry.active.pd_mondrian_bins or None,
        )
        emi_int = compute_emi_interval(float(pred_emis[i]), registry.active.emi_conformal_q)
        res = evaluate_application(
            app_data, float(probs[i]), float(pred_emis[i]), pd_interval=pd_int, emi_interval=emi_int
        )

        # Top 3 absolute SHAP drivers
        top_idx = np.argsort(np.abs(shap_mat[i]))[::-1][:3]
        reasons = [f"{FEATURE_LABELS.get(feat_names[j], feat_names[j])} ({shap_mat[i, j]:+.2f})" for j in top_idx]

        scored_rows.append(
            {
                "row": row_num,
                "pan": app_data.get("pan", ""),
                "purpose": app_data["purpose"],
                "requested_loan": res["requested_loan"],
                "recommended_loan": res["recommended_loan"],
                "decision": res["decision"],
                "decision_tone": res["decision_tone"],
                "risk_category": res["risk_category"],
                "pd_pct": res["risk_pct"],
                "foir_pct": res["foir_pct"],
                "offered_apr_pct": res["offered_apr_pct"],
                "expected_loss": res["expected_loss"],
                "top_reasons": "; ".join(reasons),
                "application": app_data,
            }
        )

    out_buf = io.StringIO()
    writer = csv.writer(out_buf)
    writer.writerow(
        [
            "Row",
            "PAN",
            "Purpose",
            "Requested INR",
            "Recommended INR",
            "Decision",
            "Risk Tier",
            "PD %",
            "FOIR %",
            "APR %",
            "Expected Loss INR",
            "Top 3 SHAP Drivers",
        ]
    )
    for r in scored_rows:
        writer.writerow(
            [
                csv_safe_cell(r[k])
                for k in (
                    "row",
                    "pan",
                    "purpose",
                    "requested_loan",
                    "recommended_loan",
                    "decision",
                    "risk_category",
                    "pd_pct",
                    "foir_pct",
                    "offered_apr_pct",
                    "expected_loss",
                    "top_reasons",
                )
            ]
        )

    summary = {
        "total": len(scored_rows),
        "approved": sum(1 for r in scored_rows if r["decision_tone"] == "approved"),
        "review": sum(1 for r in scored_rows if r["decision_tone"] == "review"),
        "rejected": sum(1 for r in scored_rows if r["decision_tone"] == "rejected"),
        "avg_pd_pct": round(float(np.mean([r["pd_pct"] for r in scored_rows])), 2),
        "total_expected_loss": round(sum(float(r["expected_loss"]) for r in scored_rows), 2),
        "error_count": len(errors),
    }

    return {"rows": scored_rows, "errors": errors, "summary": summary, "csv_output": out_buf.getvalue()}
