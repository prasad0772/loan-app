"""Persistent bulk CSV batch underwriting routes (Officer & Admin roles)."""

from __future__ import annotations

import uuid

from flask import Blueprint, Response, abort, current_app, flash, redirect, render_template, request, url_for

from ml.config import ROLE_ADMIN, ROLE_OFFICER
from ml.db import db
from ml.models import BatchRun
from ml.recourse import generate_counterfactual_recourse
from ml.security import get_current_user, record_audit_event, roles_required, verify_csrf
from routes.underwriting import persist_application
from services.batch import build_template_csv, score_batch_csv

batch_bp = Blueprint("batch", __name__, url_prefix="/batch")


@batch_bp.route("", methods=["GET", "POST"])
@roles_required(ROLE_OFFICER, ROLE_ADMIN)
def batch_home():
    user = get_current_user()
    active_run: BatchRun | None = None
    batch_result = None
    error = None

    if request.method == "POST":
        if not verify_csrf():
            error = "Invalid session token. Please refresh and retry."
        else:
            file_obj = request.files.get("csv_file")
            if file_obj is None or not file_obj.filename:
                error = "Please select a CSV file to upload."
            elif not file_obj.filename.lower().endswith(".csv"):
                error = "Only .csv files are accepted."
            else:
                raw_bytes = file_obj.read(2 * 1024 * 1024 + 1)
                if len(raw_bytes) > 2 * 1024 * 1024:
                    error = "CSV file exceeds the 2 MB maximum limit."
                else:
                    try:
                        text = raw_bytes.decode("utf-8-sig")
                        registry = current_app.extensions["models"]
                        batch_result = score_batch_csv(text, registry)
                        batch_id = f"BR-{uuid.uuid4().hex[:8].upper()}"
                        active_run = BatchRun(
                            id=batch_id,
                            user_id=user.id,
                            filename=file_obj.filename[:160],
                            total_rows=int(batch_result["summary"]["total"]),
                            error_count=int(batch_result["summary"].get("error_count", 0)),
                            committed_to_history=False,
                            summary_json=batch_result["summary"],
                            rows_json=batch_result["rows"],
                            csv_output=batch_result["csv_output"],
                        )
                        db.session.add(active_run)
                        db.session.commit()
                        record_audit_event(
                            "batch.scored", resource_id=batch_id, detail=f"total={active_run.total_rows}"
                        )
                        if active_run.total_rows > 0:
                            flash(f"Scored {active_run.total_rows} applicants (Batch {batch_id}).", "success")
                    except (UnicodeDecodeError, ValueError) as exc:
                        error = str(exc)

    recent_runs = BatchRun.query.order_by(BatchRun.created_at.desc()).limit(10).all()
    if active_run is None and recent_runs and request.method == "GET":
        req_id = request.args.get("run", "").strip()
        if req_id:
            active_run = db.session.get(BatchRun, req_id)
            if active_run:
                batch_result = {
                    "rows": active_run.rows_json,
                    "errors": [],
                    "summary": active_run.summary_json,
                    "csv_output": active_run.csv_output,
                }

    return render_template(
        "batch.html", result=batch_result, active_run=active_run, recent_runs=recent_runs, error=error
    )


@batch_bp.route("/<batch_id>/commit", methods=["POST"])
@roles_required(ROLE_OFFICER, ROLE_ADMIN)
def commit_batch(batch_id: str):
    if not verify_csrf():
        flash("Invalid session token.", "error")
        return redirect(url_for("batch.batch_home"))
    run = db.session.get(BatchRun, batch_id)
    if run is None:
        abort(404)
    if run.committed_to_history:
        flash(f"Batch {batch_id} has already been committed to history.", "info")
        return redirect(url_for("batch.batch_home", run=batch_id))

    registry = current_app.extensions["models"]
    user = get_current_user()
    committed = 0
    for row in run.rows_json:
        app_data = row.get("application")
        if not app_data:
            continue
        res, exp = registry.score(app_data)
        recourse = generate_counterfactual_recourse(app_data, res, registry.score, max_suggestions=3)
        persist_application(app_data, res, exp, recourse, registry, user.id)
        committed += 1

    run.committed_to_history = True
    db.session.commit()
    record_audit_event("batch.committed", resource_id=batch_id, detail=f"rows={committed}")
    flash(f"Committed {committed} scored applications from {batch_id} into History & Portfolio.", "success")
    return redirect(url_for("batch.batch_home", run=batch_id))


@batch_bp.route("/template.csv")
@roles_required(ROLE_OFFICER, ROLE_ADMIN)
def download_template():
    return Response(
        build_template_csv(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=credilens_batch_template.csv"},
    )


@batch_bp.route("/<batch_id>/download.csv")
@roles_required(ROLE_OFFICER, ROLE_ADMIN)
def download_results(batch_id: str):
    run = db.session.get(BatchRun, batch_id)
    if run is None:
        abort(404)
    return Response(
        run.csv_output,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=credilens_{batch_id}.csv"},
    )
