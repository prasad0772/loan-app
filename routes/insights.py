"""Model Insights, Fairness & Drift Monitoring, Portfolio Analytics, and Model Registry Admin."""

from __future__ import annotations

import pandas as pd
from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, url_for

from ml.config import ROLE_ADMIN, ROLE_OFFICER
from ml.db import db
from ml.drift import evaluate_drift
from ml.features import engineer_features_dataframe
from ml.models import Application, ModelVersion
from ml.security import login_required, record_audit_event, roles_required, verify_csrf
from services.analytics import build_portfolio_analytics

insights_bp = Blueprint("insights", __name__)


def compute_live_drift(registry) -> dict:
    rows = Application.query.order_by(Application.created_at.desc()).limit(500).all()
    if not rows:
        return evaluate_drift(registry.metadata.get("drift_baseline", {}), pd.DataFrame())
    raw_df = pd.DataFrame([r.application_json for r in rows])
    eng = engineer_features_dataframe(raw_df)
    return evaluate_drift(registry.metadata.get("drift_baseline", {}), eng)


@insights_bp.route("/model-insights")
@login_required
def model_insights():
    registry = current_app.extensions["models"]
    drift_report = compute_live_drift(registry)
    return render_template(
        "model_insights.html",
        metrics=registry.metrics,
        metadata=registry.metadata,
        drift=drift_report,
    )


@insights_bp.route("/portfolio")
@roles_required(ROLE_OFFICER, ROLE_ADMIN)
def portfolio():
    apps = Application.query.order_by(Application.created_at.desc()).limit(2000).all()
    analytics = build_portfolio_analytics(apps)
    return render_template("portfolio.html", analytics=analytics)


@insights_bp.route("/admin/models", methods=["GET"])
@roles_required(ROLE_ADMIN)
def model_registry():
    if not current_app.config.get("ENABLE_MODEL_ADMIN", True):
        abort(404)
    registry = current_app.extensions["models"]
    versions = ModelVersion.query.order_by(ModelVersion.promoted_at.desc()).all()

    # Compute Shadow vs Active A/B disagreement analytics
    shadow_apps = Application.query.filter(Application.shadow_result_json.isnot(None)).all()
    ab_stats = {"total": len(shadow_apps), "disagree_count": 0, "disagree_rate_pct": 0.0, "avg_pd_diff": 0.0}
    if shadow_apps:
        disagree = sum(1 for a in shadow_apps if (a.shadow_result_json or {}).get("decision") != a.decision)
        avg_diff = sum(
            abs(float((a.shadow_result_json or {}).get("risk_pct", a.risk_pct)) - float(a.risk_pct))
            for a in shadow_apps
        ) / len(shadow_apps)
        ab_stats = {
            "total": len(shadow_apps),
            "disagree_count": disagree,
            "disagree_rate_pct": round(disagree / len(shadow_apps) * 100.0, 1),
            "avg_pd_diff": round(avg_diff, 2),
        }

    return render_template(
        "admin_models.html",
        versions=versions,
        active_version=registry.version,
        shadow_version=registry.shadow.version if registry.shadow else None,
        ab_stats=ab_stats,
    )


@insights_bp.route("/admin/models/<version>/action", methods=["POST"])
@roles_required(ROLE_ADMIN)
def model_action(version: str):
    if not current_app.config.get("ENABLE_MODEL_ADMIN", True):
        abort(404)
    if not verify_csrf():
        return redirect(url_for("insights.model_registry"))
    action = request.form.get("action", "").strip()
    rec = db.session.get(ModelVersion, version)
    if rec is None:
        flash(f"Model version '{version}' not found.", "error")
        return redirect(url_for("insights.model_registry"))

    registry = current_app.extensions["models"]
    if action == "promote":
        for other in ModelVersion.query.filter_by(status="active").all():
            other.status = "archived"
        rec.status = "active"
        db.session.commit()
        registry.activate_from_record(rec)
        record_audit_event("model.promoted", resource_id=version)
        flash(f"Promoted model v{version} to active production.", "success")
    elif action == "shadow":
        for other in ModelVersion.query.filter_by(status="shadow").all():
            other.status = "archived"
        rec.status = "shadow"
        db.session.commit()
        registry.set_shadow_from_record(rec)
        record_audit_event("model.shadow_set", resource_id=version)
        flash(f"Configured model v{version} for silent shadow scoring.", "info")
    elif action == "disable_shadow":
        rec.status = "archived"
        db.session.commit()
        registry.set_shadow_from_record(None)
        record_audit_event("model.shadow_disabled", resource_id=version)
        flash("Disabled shadow model scoring.", "info")
    return redirect(url_for("insights.model_registry"))
