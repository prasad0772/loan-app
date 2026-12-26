"""Core underwriting UI routes: Evaluate, PDF parse, PAN lookup, History, PDF export, Compare."""

from __future__ import annotations

import csv
import io
import uuid
from typing import Any

from flask import (
    Blueprint,
    Response,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    url_for,
)

from ml.config import (
    BASE_INTEREST_RATE,
    FIELD_BOUNDS,
    HOME_OWNERSHIP_CATEGORIES,
    HOME_OWNERSHIP_LABELS,
    PURPOSE_CATEGORIES,
    PURPOSE_LABELS,
    RISK_LOW_MAX,
    RISK_MEDIUM_MAX,
    RISK_REJECT_THRESHOLD,
    ROLE_ADMIN,
    ROLE_OFFICER,
    SAFE_FOIR_LIMIT,
)
from ml.db import db
from ml.features import ValidationError, validate_application_input, validate_pan
from ml.models import Application, Customer
from ml.recourse import generate_counterfactual_recourse
from ml.security import csv_safe_cell, get_current_user, login_required, record_audit_event, verify_csrf
from services.doc_parser import extract_fields_from_pdf, ocr_available
from services.pdf_report import generate_decision_pdf

underwriting_bp = Blueprint("underwriting", __name__)

DEMO_PANS = [
    {"pan": "QWERT1357P", "label": "Strong Profile", "hint": "₹11L income · Clean credit"},
    {"pan": "ABCDE1234F", "label": "Balanced Profile", "hint": "₹6L income · Existing loan"},
    {"pan": "LMNOP4321Z", "label": "Moderate Risk", "hint": "₹9L income · 1 public record"},
    {"pan": "TESTP1111A", "label": "High Risk", "hint": "₹3L income · Past delinquencies"},
]


def _customer_to_form_values(customer: Customer) -> dict[str, Any]:
    return {
        "pan": customer.pan,
        "annual_inc": customer.annual_inc,
        "monthly_debt": customer.monthly_debt,
        "emp_length": customer.emp_length,
        "savings": customer.savings,
        "delinq_2yrs": customer.delinq_2yrs,
        "pub_rec": customer.pub_rec,
        "revol_util": customer.revol_util,
        "total_acc": customer.total_acc,
        "home_ownership": customer.home_ownership,
        "purpose": customer.purpose,
        "has_existing_loan": "yes" if int(customer.has_existing_loan) == 1 else "no",
        "existing_loan_amount": customer.existing_loan_amount,
        "existing_loan_remaining": customer.existing_loan_remaining,
        "existing_loan_emi": customer.existing_loan_emi,
        "existing_loan_tenure": customer.existing_loan_tenure,
    }


def _form_context(**kwargs: Any) -> dict[str, Any]:
    ctx: dict[str, Any] = {
        "form_values": {},
        "error": None,
        "error_field": None,
        "pan_notice": None,
        "doc_warnings": [],
        "ocr_available": ocr_available(),
        "demo_pans": DEMO_PANS,
        "home_categories": [(c, HOME_OWNERSHIP_LABELS[c]) for c in HOME_OWNERSHIP_CATEGORIES],
        "purpose_categories": [(c, PURPOSE_LABELS[c]) for c in PURPOSE_CATEGORIES],
        "bounds": FIELD_BOUNDS,
        "base_rate_pct": round(BASE_INTEREST_RATE * 100.0, 2),
        "safe_foir_pct": round(SAFE_FOIR_LIMIT * 100.0, 0),
        "risk_thresholds": {
            "low_max": int(RISK_LOW_MAX * 100),
            "medium_max": int(RISK_MEDIUM_MAX * 100),
            "reject_min": int(RISK_REJECT_THRESHOLD * 100),
        },
    }
    ctx.update(kwargs)
    return ctx


def persist_application(
    application: dict[str, Any],
    result: dict[str, Any],
    explanation: dict[str, Any],
    recourse: list[dict[str, Any]],
    registry,
    user_id: int | None,
) -> Application:
    record_id = f"CL-{uuid.uuid4().hex[:8].upper()}"
    pan = str(application.get("pan") or "").strip().upper()
    cust = Customer.query.filter_by(pan=pan).first() if pan else None

    needs_review = result["decision"] in ("Manual Review Required", "Secured Manual Review", "Partially Approved")
    workflow_status = "pending_review" if needs_review else "completed"

    shadow_ver, shadow_res = registry.score_shadow(application)

    rec = Application(
        id=record_id,
        user_id=user_id,
        customer_id=cust.id if cust else None,
        pan=pan,
        decision=result["decision"],
        decision_tone=result["decision_tone"],
        workflow_status=workflow_status,
        risk_category=result["risk_category"],
        risk_pct=float(result["risk_pct"]),
        pd_low_pct=float(result.get("pd_low_pct", result["risk_pct"])),
        pd_high_pct=float(result.get("pd_high_pct", result["risk_pct"])),
        requested_loan=float(result["requested_loan"]),
        recommended_loan=float(result["recommended_loan"]),
        approval_pct=float(result["approval_percentage"]),
        foir_pct=float(result["foir_pct"]),
        lgd=float(result.get("lgd", 0.45)),
        ead=float(result.get("ead", result["requested_loan"])),
        expected_loss=float(result.get("expected_loss", 0.0)),
        offered_apr_pct=float(result.get("offered_apr_pct", result.get("indicative_apr_pct", 11.5))),
        purpose=str(application.get("purpose", "")),
        home_ownership=str(application.get("home_ownership", "")),
        model_version=registry.version,
        shadow_model_version=shadow_ver,
        shadow_result_json=shadow_res,
        application_json=application,
        result_json=result,
        explanation_json=explanation,
        recourse_json=recourse,
    )
    db.session.add(rec)
    db.session.commit()
    return rec


def _can_view_application(rec: Application, user) -> bool:
    if user is None:
        return False
    if user.role in (ROLE_OFFICER, ROLE_ADMIN):
        return True
    return rec.user_id == user.id


@underwriting_bp.route("/")
@login_required
def home():
    prefill_pan = request.args.get("pan", "").strip()
    if prefill_pan:
        try:
            pan = validate_pan(prefill_pan)
            cust = Customer.query.filter_by(pan=pan).first()
            if cust:
                return render_template(
                    "index.html",
                    **_form_context(
                        form_values=_customer_to_form_values(cust),
                        pan_notice=f"Loaded profile for PAN {pan}. Enter requested loan amount, EMI, and collateral to evaluate.",
                    ),
                )
        except ValidationError:
            pass
    return render_template("index.html", **_form_context())


@underwriting_bp.route("/fetch_pan", methods=["POST"])
@login_required
def fetch_pan():
    if not verify_csrf():
        return render_template("index.html", **_form_context(error="Session expired. Please retry.")), 400
    try:
        pan = validate_pan(request.form.get("pan"))
    except ValidationError as exc:
        return render_template("index.html", **_form_context(error=exc.message, error_field=exc.field)), 400

    cust = Customer.query.filter_by(pan=pan).first()
    if not cust:
        return render_template(
            "index.html",
            **_form_context(
                form_values={"pan": pan},
                error=f"PAN '{pan}' was not found in the customer directory.",
                error_field="pan",
            ),
        ), 404

    return render_template(
        "index.html",
        **_form_context(
            form_values=_customer_to_form_values(cust),
            pan_notice=f"Verified & loaded profile for PAN {pan}. Fill in Loan Details and Collateral to evaluate.",
        ),
    )


@underwriting_bp.route("/parse-document", methods=["POST"])
@login_required
def parse_document():
    if not verify_csrf():
        return render_template("index.html", **_form_context(error="Session expired. Please retry.")), 400
    pdf_file = request.files.get("document_pdf")
    if pdf_file is None or not pdf_file.filename:
        return render_template(
            "index.html", **_form_context(error="Please choose a PDF salary slip or bank statement.")
        ), 400
    try:
        raw_bytes = pdf_file.read(5 * 1024 * 1024 + 1)
        parsed = extract_fields_from_pdf(raw_bytes)
    except ValueError as exc:
        return render_template("index.html", **_form_context(error=str(exc))), 400

    extracted = parsed["extracted"]
    notice = (
        f"Extracted {len(extracted)} field(s) from '{pdf_file.filename}'. Please review and confirm before submitting."
        if extracted
        else None
    )
    return render_template(
        "index.html",
        **_form_context(form_values=extracted, pan_notice=notice, doc_warnings=parsed["warnings"]),
    )


@underwriting_bp.route("/predict", methods=["POST"])
@login_required
def predict():
    raw_form = {k: v for k, v in request.form.items() if k != "csrf_token"}
    if not verify_csrf():
        return render_template(
            "index.html", **_form_context(form_values=raw_form, error="Session expired. Please resubmit.")
        ), 400

    try:
        application = validate_application_input(raw_form)
    except ValidationError as exc:
        return render_template(
            "index.html", **_form_context(form_values=raw_form, error=exc.message, error_field=exc.field)
        ), 400

    registry = current_app.extensions["models"]
    user = get_current_user()
    result, explanation = registry.score(application)
    recourse = generate_counterfactual_recourse(application, result, registry.score, max_suggestions=3)
    saved = persist_application(application, result, explanation, recourse, registry, user.id)
    record_audit_event("application.scored", resource_id=saved.id, detail=f"decision={result['decision']}")

    return render_template(
        "result.html",
        record_id=saved.id,
        evaluated_at=saved.created_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
        application=application,
        result=result,
        explanation=explanation,
        recourse=recourse,
        app_record=saved,
        review_events=saved.review_events,
        metadata=registry.metadata,
        from_history=False,
    )


@underwriting_bp.route("/history")
@login_required
def history_page():
    user = get_current_user()
    decision_filter = request.args.get("decision", "").strip()
    risk_filter = request.args.get("risk", "").strip()
    q = request.args.get("q", "").strip().upper()

    query = Application.query
    if user.role not in (ROLE_OFFICER, ROLE_ADMIN):
        query = query.filter_by(user_id=user.id)
    if decision_filter:
        query = query.filter(
            (Application.final_decision == decision_filter)
            | ((Application.final_decision.is_(None)) & (Application.decision == decision_filter))
        )
    if risk_filter:
        query = query.filter_by(risk_category=risk_filter)
    if q:
        like = f"%{q}%"
        query = query.filter(
            (Application.id.like(like)) | (Application.pan.like(like)) | (Application.purpose.ilike(like))
        )

    rows = query.order_by(Application.created_at.desc()).limit(200).all()
    records = [r.to_summary_dict() for r in rows]

    all_scope = (
        Application.query if user.role in (ROLE_OFFICER, ROLE_ADMIN) else Application.query.filter_by(user_id=user.id)
    )
    all_rows = all_scope.all()
    stats = {
        "total": len(all_rows),
        "approved": sum(1 for r in all_rows if r.decision_tone == "approved"),
        "review": sum(1 for r in all_rows if r.decision_tone == "review"),
        "rejected": sum(1 for r in all_rows if r.decision_tone == "rejected"),
        "avg_risk_pct": round(sum(float(r.risk_pct) for r in all_rows) / len(all_rows), 1) if all_rows else 0.0,
        "total_recommended": round(sum(float(r.recommended_loan) for r in all_rows), 2),
        "ephemeral": bool(current_app.config.get("EPHEMERAL_DB")),
    }
    decisions = [
        "Approved",
        "Secured Approval",
        "Approved with Conditions",
        "Partially Approved",
        "Secured Manual Review",
        "Manual Review Required",
        "Rejected",
    ]
    return render_template(
        "history.html",
        records=records,
        stats=stats,
        decisions=decisions,
        risk_tiers=["Low", "Medium", "High", "Very High"],
        decision_filter=decision_filter,
        risk_filter=risk_filter,
        query=request.args.get("q", "").strip(),
    )


@underwriting_bp.route("/history/<record_id>")
@login_required
def history_detail(record_id: str):
    rec = db.session.get(Application, record_id)
    if rec is None:
        abort(404)
    user = get_current_user()
    if not _can_view_application(rec, user):
        abort(403)

    registry = current_app.extensions["models"]
    return render_template(
        "result.html",
        record_id=rec.id,
        evaluated_at=rec.created_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
        application=rec.application_json,
        result=rec.result_json,
        explanation=rec.explanation_json,
        recourse=rec.recourse_json or [],
        app_record=rec,
        review_events=rec.review_events,
        metadata=registry.metadata,
        from_history=True,
    )


@underwriting_bp.route("/history/<record_id>/report.pdf")
@login_required
def download_pdf(record_id: str):
    rec = db.session.get(Application, record_id)
    if rec is None:
        abort(404)
    user = get_current_user()
    if not _can_view_application(rec, user):
        abort(403)

    pdf_bytes = generate_decision_pdf(
        record_id=rec.id,
        evaluated_at=rec.created_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
        application=rec.application_json,
        result=rec.result_json,
        explanation=rec.explanation_json,
        recourse=rec.recourse_json or [],
        model_version=rec.model_version,
    )
    record_audit_event("application.pdf_downloaded", resource_id=rec.id)
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={"Content-Disposition": f"attachment; filename=CrediLens_{rec.id}.pdf"},
    )


@underwriting_bp.route("/history/<record_id>/delete", methods=["POST"])
@login_required
def history_delete(record_id: str):
    if not verify_csrf():
        return redirect(url_for("underwriting.history_page"))
    rec = db.session.get(Application, record_id)
    user = get_current_user()
    if rec and _can_view_application(rec, user):
        db.session.delete(rec)
        db.session.commit()
        record_audit_event("application.deleted", resource_id=record_id)
        flash(f"Deleted decision record {record_id}.", "info")
    return redirect(url_for("underwriting.history_page"))


@underwriting_bp.route("/history/export.csv")
@login_required
def history_export_csv():
    user = get_current_user()
    query = (
        Application.query if user.role in (ROLE_OFFICER, ROLE_ADMIN) else Application.query.filter_by(user_id=user.id)
    )
    records = [r.to_summary_dict() for r in query.order_by(Application.created_at.desc()).limit(500).all()]

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Decision ID",
            "Timestamp (UTC)",
            "PAN",
            "Decision",
            "Workflow Status",
            "Risk Tier",
            "Default PD (%)",
            "Requested Loan (INR)",
            "Recommended Loan (INR)",
            "Eligible (%)",
            "FOIR (%)",
            "Expected Loss (INR)",
            "Offered APR (%)",
            "Purpose",
            "Model Version",
        ]
    )
    for r in records:
        writer.writerow(
            [
                csv_safe_cell(r[k])
                for k in (
                    "id",
                    "created_at",
                    "pan",
                    "decision",
                    "workflow_status",
                    "risk_category",
                    "risk_pct",
                    "requested_loan",
                    "recommended_loan",
                    "approval_pct",
                    "foir_pct",
                    "expected_loss",
                    "offered_apr_pct",
                    "purpose",
                    "model_version",
                )
            ]
        )
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=credilens_decision_history.csv"},
    )


@underwriting_bp.route("/compare")
@login_required
def compare():
    user = get_current_user()
    raw_ids = [s.strip() for s in request.args.get("ids", "").split(",") if s.strip()][:3]
    preset_id = request.args.get("preset_for", "").strip()
    registry = current_app.extensions["models"]

    columns: list[dict[str, Any]] = []
    if preset_id:
        base_rec = db.session.get(Application, preset_id)
        if base_rec is None or not _can_view_application(base_rec, user):
            abort(404)
        base_app = dict(base_rec.application_json)
        scenarios = [
            ("Current Application", base_app),
            ("With Collateral", {**base_app, "collateral": 1}),
            (
                "25% Lower Loan",
                {**base_app, "loan_amnt": round(max(10_000.0, float(base_app["loan_amnt"]) * 0.75), -3)},
            ),
        ]
        if int(base_app.get("has_existing_loan", 0)) == 1:
            scenarios.append(
                (
                    "Existing Loan Paid Off",
                    {
                        **base_app,
                        "has_existing_loan": 0,
                        "existing_loan_amount": 0.0,
                        "existing_loan_remaining": 0.0,
                        "existing_loan_emi": 0.0,
                        "existing_loan_tenure": 0.0,
                    },
                )
            )
        for label, app_data in scenarios[:3]:
            res, exp = registry.score(app_data)
            columns.append(
                {"label": label, "id": base_rec.id, "application": app_data, "result": res, "explanation": exp}
            )
    else:
        for rid in raw_ids:
            rec = db.session.get(Application, rid)
            if rec and _can_view_application(rec, user):
                columns.append(
                    {
                        "label": f"{rec.id} ({rec.pan or 'Applicant'})",
                        "id": rec.id,
                        "application": rec.application_json,
                        "result": rec.result_json,
                        "explanation": rec.explanation_json,
                    }
                )

    return render_template(
        "compare.html", columns=columns, base_pd=columns[0]["result"]["risk_pct"] if columns else 0.0
    )
