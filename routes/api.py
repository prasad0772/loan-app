"""REST JSON API + OpenAPI 3.1 specification and offline interactive API docs."""

from __future__ import annotations

import xgboost as xgb
from flask import Blueprint, abort, current_app, jsonify, render_template, request

from ml.config import ROLE_ADMIN, ROLE_OFFICER
from ml.features import ValidationError, validate_application_input, validate_pan
from ml.models import Application, Customer
from ml.recourse import generate_counterfactual_recourse
from ml.security import get_current_user, login_required, roles_required
from routes.insights import compute_live_drift
from routes.underwriting import persist_application
from services.analytics import build_portfolio_analytics

api_bp = Blueprint("api", __name__, url_prefix="/api")

OPENAPI_SPEC = {
    "openapi": "3.1.0",
    "info": {
        "title": "CrediLens Underwriting API",
        "version": "3.0.0",
        "description": "Calibrated XGBoost credit-risk scoring, exact TreeSHAP XAI, counterfactual recourse, pricing, drift monitoring, and portfolio analytics.",
    },
    "components": {
        "securitySchemes": {
            "bearerAuth": {"type": "http", "scheme": "bearer", "bearerFormat": "JWT"},
            "apiKeyAuth": {"type": "apiKey", "in": "header", "name": "X-API-Key"},
        }
    },
    "paths": {
        "/api/health": {"get": {"summary": "Public service health check", "responses": {"200": {"description": "OK"}}}},
        "/api/auth/token": {
            "post": {
                "summary": "Exchange email/password for short-lived JWT",
                "responses": {"200": {"description": "JWT issued"}, "401": {"description": "Invalid credentials"}},
            }
        },
        "/api/predict": {
            "post": {
                "summary": "Score loan application with PD, conformal interval, TreeSHAP, EL/APR & recourse",
                "security": [{"bearerAuth": []}, {"apiKeyAuth": []}],
                "responses": {
                    "200": {"description": "Scored decision payload"},
                    "400": {"description": "Validation error"},
                    "401": {"description": "Unauthorized"},
                },
            }
        },
        "/api/customers/{pan}": {
            "get": {
                "summary": "Lookup customer profile by 10-char PAN",
                "security": [{"bearerAuth": []}, {"apiKeyAuth": []}],
                "responses": {"200": {"description": "Customer JSON"}, "404": {"description": "Not found"}},
            }
        },
        "/api/metrics": {
            "get": {
                "summary": "Model evaluation benchmark, fairness & calibration JSON",
                "security": [{"bearerAuth": []}, {"apiKeyAuth": []}],
                "responses": {"200": {"description": "Metrics JSON"}},
            }
        },
        "/api/drift": {
            "get": {
                "summary": "Live PSI and KS data drift report",
                "security": [{"bearerAuth": []}, {"apiKeyAuth": []}],
                "responses": {"200": {"description": "Drift JSON"}},
            }
        },
        "/api/portfolio": {
            "get": {
                "summary": "Portfolio exposure & Expected Loss analytics (Officer/Admin)",
                "security": [{"bearerAuth": []}, {"apiKeyAuth": []}],
                "responses": {"200": {"description": "Analytics JSON"}, "403": {"description": "Forbidden"}},
            }
        },
        "/api/history": {
            "get": {
                "summary": "Filtered decision audit history",
                "security": [{"bearerAuth": []}, {"apiKeyAuth": []}],
                "responses": {"200": {"description": "History JSON"}},
            }
        },
    },
}


@api_bp.route("/health")
def api_health():
    registry = current_app.extensions["models"]
    return jsonify(
        {
            "status": "ok",
            "app": "CrediLens",
            "model_version": registry.version,
            "shadow_model_version": registry.shadow.version if registry.shadow else None,
            "xgboost_version": xgb.__version__,
            "feature_count": len(registry.default_features),
        }
    )


@api_bp.route("/customers/<pan>")
@login_required
def api_customer(pan: str):
    try:
        normalized = validate_pan(pan)
    except ValidationError as exc:
        return jsonify({"error": exc.message, "field": exc.field}), 400
    cust = Customer.query.filter_by(pan=normalized).first()
    if cust is None:
        return jsonify({"error": f"PAN '{normalized}' not found."}), 404
    return jsonify({"customer": cust.to_dict()})


@api_bp.route("/predict", methods=["POST"])
@login_required
def api_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400
    try:
        application = validate_application_input(payload)
    except ValidationError as exc:
        return jsonify({"error": exc.message, "field": exc.field}), 400

    registry = current_app.extensions["models"]
    user = get_current_user()
    result, explanation = registry.score(application)
    include_recourse = bool(payload.get("include_recourse", True))
    recourse = (
        generate_counterfactual_recourse(application, result, registry.score, max_suggestions=3)
        if include_recourse
        else []
    )

    save_flag = bool(payload.get("save_history", True))
    decision_id = None
    evaluated_at = None
    if save_flag:
        saved = persist_application(application, result, explanation, recourse, registry, user.id)
        decision_id = saved.id
        evaluated_at = saved.created_at.strftime("%Y-%m-%d %H:%M:%S UTC")

    return jsonify(
        {
            "decision_id": decision_id,
            "evaluated_at": evaluated_at,
            "model_version": registry.version,
            "application": application,
            "decision": result,
            "explainability": explanation,
            "recourse": recourse,
        }
    )


@api_bp.route("/metrics")
@login_required
def api_metrics():
    return jsonify(current_app.extensions["models"].metrics)


@api_bp.route("/drift")
@login_required
def api_drift():
    return jsonify(compute_live_drift(current_app.extensions["models"]))


@api_bp.route("/portfolio")
@roles_required(ROLE_OFFICER, ROLE_ADMIN)
def api_portfolio():
    apps = Application.query.order_by(Application.created_at.desc()).limit(2000).all()
    return jsonify(build_portfolio_analytics(apps))


@api_bp.route("/history")
@login_required
def api_history():
    user = get_current_user()
    query = (
        Application.query if user.role in (ROLE_OFFICER, ROLE_ADMIN) else Application.query.filter_by(user_id=user.id)
    )
    decision_f = request.args.get("decision", "").strip()
    risk_f = request.args.get("risk", "").strip()
    q = request.args.get("q", "").strip().upper()
    limit_raw = request.args.get("limit", "50")
    limit = max(1, min(int(limit_raw) if limit_raw.isdigit() else 50, 500))

    if decision_f:
        query = query.filter_by(decision=decision_f)
    if risk_f:
        query = query.filter_by(risk_category=risk_f)
    if q:
        like = f"%{q}%"
        query = query.filter(
            (Application.id.like(like)) | (Application.pan.like(like)) | (Application.purpose.ilike(like))
        )

    rows = [r.to_summary_dict() for r in query.order_by(Application.created_at.desc()).limit(limit).all()]
    return jsonify({"count": len(rows), "records": rows})


@api_bp.route("/openapi.json")
def openapi_json():
    if not current_app.config.get("ENABLE_API_DOCS", True):
        abort(404)
    return jsonify(OPENAPI_SPEC)


@api_bp.route("/docs")
def api_docs():
    if not current_app.config.get("ENABLE_API_DOCS", True):
        abort(404)
    return render_template(
        "api_docs.html", spec=OPENAPI_SPEC, api_keys_enabled=bool(current_app.config.get("ENABLE_API_KEYS", True))
    )
