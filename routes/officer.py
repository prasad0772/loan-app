"""Manual review & credit-officer queue with immutable ReviewEvent audit timeline."""

from __future__ import annotations

from flask import Blueprint, abort, flash, redirect, render_template, request, url_for

from ml.config import ROLE_ADMIN, ROLE_OFFICER
from ml.db import db
from ml.models import Application, ReviewEvent
from ml.security import get_current_user, record_audit_event, roles_required, verify_csrf

officer_bp = Blueprint("officer", __name__, url_prefix="/officer")

REVIEWABLE_STATUSES = ("pending_review", "in_review")
ALLOWED_ACTIONS = {
    "claim": ("in_review", None),
    "approve": ("completed", "Approved"),
    "approve_conditions": ("completed", "Approved with Conditions"),
    "decline": ("completed", "Rejected"),
}


@officer_bp.route("/queue")
@roles_required(ROLE_OFFICER, ROLE_ADMIN)
def queue():
    status_filter = request.args.get("status", "pending").strip()
    query = Application.query
    if status_filter == "pending":
        query = query.filter(Application.workflow_status.in_(REVIEWABLE_STATUSES))
    elif status_filter == "in_review":
        query = query.filter_by(workflow_status="in_review")
    elif status_filter == "completed":
        query = query.filter_by(workflow_status="completed")

    items = query.order_by(Application.created_at.desc()).limit(200).all()
    counts = {
        "pending": Application.query.filter(Application.workflow_status.in_(REVIEWABLE_STATUSES)).count(),
        "in_review": Application.query.filter_by(workflow_status="in_review").count(),
        "completed": Application.query.filter_by(workflow_status="completed").count(),
    }
    return render_template("officer_queue.html", items=items, status_filter=status_filter, counts=counts)


@officer_bp.route("/review/<record_id>", methods=["POST"])
@roles_required(ROLE_OFFICER, ROLE_ADMIN)
def submit_review(record_id: str):
    if not verify_csrf():
        flash("Invalid session token.", "error")
        return redirect(url_for("underwriting.history_detail", record_id=record_id))

    app_rec = db.session.get(Application, record_id)
    if app_rec is None:
        abort(404)

    action = request.form.get("action", "").strip()
    remark = request.form.get("remark", "").strip()
    if action not in ALLOWED_ACTIONS:
        flash("Invalid review action.", "error")
        return redirect(url_for("underwriting.history_detail", record_id=record_id))
    if len(remark) < 5:
        flash("Please provide a brief underwriting justification (at least 5 characters).", "error")
        return redirect(url_for("underwriting.history_detail", record_id=record_id))

    to_status, override_decision = ALLOWED_ACTIONS[action]
    officer = get_current_user()
    from_status = app_rec.workflow_status

    evt = ReviewEvent(
        application_id=app_rec.id,
        reviewer_id=officer.id,
        reviewer_name=officer.full_name,
        from_status=from_status,
        to_status=to_status,
        override_decision=override_decision,
        remark=remark[:1000],
    )
    app_rec.workflow_status = to_status
    app_rec.assigned_officer_id = officer.id
    if override_decision:
        app_rec.final_decision = override_decision
        app_rec.decision_tone = (
            "approved"
            if override_decision == "Approved"
            else ("rejected" if override_decision == "Rejected" else "review")
        )
        if override_decision == "Rejected":
            app_rec.recommended_loan = 0.0
            app_rec.approval_pct = 0.0
            app_rec.expected_loss = 0.0
    db.session.add(evt)
    db.session.commit()

    record_audit_event("officer.review", resource_id=app_rec.id, detail=f"{action} -> {override_decision or to_status}")
    flash(f"Recorded review action ({override_decision or 'In Review'}) for {app_rec.id}.", "success")
    return redirect(url_for("underwriting.history_detail", record_id=record_id))
