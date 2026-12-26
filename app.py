"""CrediLens v3.0 — Modular Flask application factory, Blueprints, DB seeding, and CLI."""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from typing import Any

import click
import pandas as pd
from flask import Flask, Response, g, render_template, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from ml.config import (
    APP_NAME,
    BASE_DIR,
    CUSTOMERS_CSV_PATH,
    DEFAULT_MODEL_PATH,
    EMI_MODEL_PATH,
    HOME_OWNERSHIP_LABELS,
    METADATA_PATH,
    MODELS_REGISTRY_DIR,
    PURPOSE_LABELS,
    ROLE_ADMIN,
    ROLE_APPLICANT,
    ROLE_OFFICER,
)
from ml.db import db, migrate, resolve_database_uri
from ml.features import format_inr
from ml.logging_setup import init_request_logging
from ml.models import Customer, ModelVersion, User
from ml.registry import ModelRegistry
from ml.security import get_csrf_token, get_current_user
from routes.api import api_bp
from routes.auth import auth_bp
from routes.batch import batch_bp
from routes.customers import customers_bp
from routes.insights import insights_bp
from routes.officer import officer_bp
from routes.underwriting import underwriting_bp


def _load_dotenv(env_path: Path) -> None:
    """Minimal stdlib .env loader (never overrides already-set environment variables)."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


_load_dotenv(BASE_DIR / ".env")


def _seed_database(flask_app: Flask, seed_users: bool = True) -> dict[str, int]:
    """Idempotently populate customers, registered model versions, and dev accounts."""
    counts = {"customers": 0, "models": 0, "users": 0}

    # 1. Seed customers from customers.csv if missing
    if CUSTOMERS_CSV_PATH.exists():
        df = pd.read_csv(CUSTOMERS_CSV_PATH)
        for _, row in df.iterrows():
            pan = str(row["pan"]).strip().upper()
            if Customer.query.filter_by(pan=pan).first() is None:
                db.session.add(
                    Customer(
                        pan=pan,
                        annual_inc=float(row["annual_inc"]),
                        monthly_debt=float(row["monthly_debt"]),
                        emp_length=float(row["emp_length"]),
                        savings=float(row["savings"]),
                        delinq_2yrs=int(row["delinq_2yrs"]),
                        pub_rec=int(row["pub_rec"]),
                        revol_util=float(row.get("revol_util", 30)),
                        total_acc=int(row.get("total_acc", 6)),
                        home_ownership=str(row.get("home_ownership", "RENT")).upper(),
                        purpose=str(row.get("purpose", "personal")).lower(),
                        has_existing_loan=int(row.get("has_existing_loan", 0)),
                        existing_loan_amount=float(row.get("existing_loan_amount", 0)),
                        existing_loan_remaining=float(row.get("existing_loan_remaining", 0)),
                        existing_loan_emi=float(row.get("existing_loan_emi", 0)),
                        existing_loan_tenure=int(row.get("existing_loan_tenure", 0)),
                    )
                )
                counts["customers"] += 1

    # 2. Register available native .ubj models in artifacts/models/
    candidates: list[tuple[Path, str]] = []
    if MODELS_REGISTRY_DIR.exists():
        for child in sorted(MODELS_REGISTRY_DIR.iterdir()):
            if child.is_dir() and (child / "model_metadata.json").exists():
                candidates.append((child, child.name.lstrip("v")))
    if not candidates and METADATA_PATH.exists():
        meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        candidates.append((DEFAULT_MODEL_PATH.parent, str(meta.get("model_version", "3.0.0"))))

    active_ver = flask_app.extensions["models"].version
    for folder, ver in candidates:
        meta_path = folder / "model_metadata.json"
        met_path = folder / "metrics.json"
        if db.session.get(ModelVersion, ver) is None and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            met = json.loads(met_path.read_text(encoding="utf-8")) if met_path.exists() else {}
            status = "active" if ver == active_ver else ("shadow" if ver == "2.0.0" else "archived")
            db.session.add(
                ModelVersion(
                    version=ver,
                    dataset_source=str(meta.get("dataset_source", "Unknown")),
                    calibrator_type=str(meta.get("calibration", {}).get("type", "platt")),
                    status=status,
                    default_model_path=str(folder / "default_model.ubj"),
                    emi_model_path=str(folder / "emi_model.ubj"),
                    metadata_json=meta,
                    metrics_json=met,
                )
            )
            counts["models"] += 1

    # 3. Seed role accounts strictly from environment variables (.env) — no hardcoded passwords
    if seed_users:
        env_accounts = [
            (
                os.environ.get("CREDILENS_ADMIN_EMAIL", "").strip().lower(),
                os.environ.get("CREDILENS_ADMIN_PASS", ""),
                "System Admin",
                ROLE_ADMIN,
            ),
            (
                os.environ.get("CREDILENS_OFFICER_EMAIL", "").strip().lower(),
                os.environ.get("CREDILENS_OFFICER_PASS", ""),
                "Credit Officer",
                ROLE_OFFICER,
            ),
            (
                os.environ.get("CREDILENS_APPLICANT_EMAIL", "").strip().lower(),
                os.environ.get("CREDILENS_APPLICANT_PASS", ""),
                "Demo Applicant",
                ROLE_APPLICANT,
            ),
        ]
        for email, pwd, name, role in env_accounts:
            if not email or not pwd:
                continue
            if User.query.filter_by(email=email).first() is None:
                u = User(email=email, full_name=name, role=role, is_active=True)
                u.set_password(pwd)
                db.session.add(u)
                counts["users"] += 1

    db.session.commit()
    return counts


def create_app(
    history_db_path: Path | str | None = None,
    testing: bool = False,
    csrf_enabled: bool | None = None,
    rate_limit_enabled: bool | None = None,
    auto_seed: bool | None = None,
    auto_create_tables: bool | None = None,
) -> Flask:
    flask_app = Flask(__name__)

    if auto_seed is None:
        auto_seed = os.environ.get("AUTO_SEED", "1").strip().lower() not in {"0", "false", "no"}
    if auto_create_tables is None:
        auto_create_tables = os.environ.get("AUTO_CREATE_TABLES", "1").strip().lower() not in {"0", "false", "no"}

    db_uri, is_ephemeral = resolve_database_uri(history_db_path)
    flask_app.config["SQLALCHEMY_DATABASE_URI"] = db_uri
    flask_app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    flask_app.config["EPHEMERAL_DB"] = is_ephemeral or bool(os.environ.get("VERCEL"))
    flask_app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
    flask_app.config["MAX_CONTENT_LENGTH"] = 6 * 1024 * 1024  # 6 MB for PDF/CSV uploads
    flask_app.config["SESSION_COOKIE_HTTPONLY"] = True
    flask_app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
    flask_app.config["TESTING"] = testing
    flask_app.config["CSRF_ENABLED"] = (not testing) if csrf_enabled is None else csrf_enabled
    flask_app.config["RATELIMIT_ENABLED"] = (not testing) if rate_limit_enabled is None else rate_limit_enabled
    flask_app.config["RATELIMIT_STORAGE_URI"] = os.environ.get("RATELIMIT_STORAGE_URI", "memory://")
    flask_app.config["ENABLE_API_DOCS"] = os.environ.get("ENABLE_API_DOCS", "1").strip() not in {"0", "false", "no"}
    flask_app.config["ENABLE_API_KEYS"] = os.environ.get("ENABLE_API_KEYS", "1").strip() not in {"0", "false", "no"}
    flask_app.config["ENABLE_MODEL_ADMIN"] = os.environ.get("ENABLE_MODEL_ADMIN", "1").strip() not in {
        "0",
        "false",
        "no",
    }

    db.init_app(flask_app)
    migrate.init_app(flask_app, db)

    limiter = Limiter(
        key_func=get_remote_address,
        app=flask_app,
        default_limits=["240 per hour", "60 per minute"],
        storage_uri=flask_app.config["RATELIMIT_STORAGE_URI"],
    )
    flask_app.extensions["limiter"] = limiter

    registry = ModelRegistry()
    flask_app.extensions["models"] = registry

    init_request_logging(flask_app)

    # Register Jinja filters & template globals
    flask_app.jinja_env.filters["inr"] = format_inr
    flask_app.jinja_env.filters["purpose_label"] = lambda c: PURPOSE_LABELS.get(
        str(c).lower(), str(c).replace("_", " ").title()
    )
    flask_app.jinja_env.filters["home_label"] = lambda c: HOME_OWNERSHIP_LABELS.get(str(c).upper(), str(c))

    @flask_app.before_request
    def generate_csp_nonce() -> None:
        g.csp_nonce = secrets.token_urlsafe(16)

    @flask_app.context_processor
    def inject_globals() -> dict[str, Any]:
        return {
            "app_name": APP_NAME,
            "model_version": registry.version,
            "csrf_token": get_csrf_token,
            "csp_nonce": lambda: getattr(g, "csp_nonce", ""),
            "current_user": get_current_user(),
            "ephemeral_storage": flask_app.config["EPHEMERAL_DB"],
        }

    @flask_app.after_request
    def set_security_headers(response: Response) -> Response:
        nonce = getattr(g, "csp_nonce", "")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        script_policy = f"'self' 'nonce-{nonce}'" if nonce else "'self'"
        response.headers.setdefault(
            "Content-Security-Policy",
            f"default-src 'self'; script-src {script_policy}; style-src 'self' 'unsafe-inline'; img-src 'self' data:;",
        )
        return response

    # Register modular Blueprints
    flask_app.register_blueprint(auth_bp)
    flask_app.register_blueprint(underwriting_bp)
    flask_app.register_blueprint(customers_bp)
    flask_app.register_blueprint(officer_bp)
    flask_app.register_blueprint(batch_bp)
    flask_app.register_blueprint(insights_bp)
    flask_app.register_blueprint(api_bp)

    @flask_app.errorhandler(403)
    def forbidden(_err):
        if request.path.startswith("/api/"):
            return {"error": "Forbidden"}, 403
        return render_template(
            "error.html", code=403, message="You do not have permission to access this resource."
        ), 403

    @flask_app.errorhandler(404)
    def not_found(_err):
        if request.path.startswith("/api/"):
            return {"error": "Resource not found."}, 404
        return render_template(
            "error.html", code=404, message="The page or decision record you requested does not exist."
        ), 404

    @flask_app.errorhandler(413)
    def payload_too_large(_err):
        if request.path.startswith("/api/"):
            return {"error": "Uploaded payload exceeds the maximum allowed size."}, 413
        return render_template("error.html", code=413, message="Uploaded file was too large (max 6 MB)."), 413

    @flask_app.errorhandler(429)
    def too_many_requests(_err):
        if request.path.startswith("/api/"):
            return {"error": "Rate limit exceeded. Please slow down and try again."}, 429
        return render_template(
            "error.html", code=429, message="Too many requests. Please wait a moment and retry."
        ), 429

    # Register CLI seed command
    @flask_app.cli.command("seed-db")
    def seed_db_cmd():
        """Create tables and idempotently seed customers, models, and demo users."""
        db.create_all()
        counts = _seed_database(flask_app)
        click.echo(f"Seeded: {counts}")

    with flask_app.app_context():
        if auto_create_tables:
            db.create_all()
        if auto_seed:
            _seed_database(flask_app)
            # Load active/shadow models recorded in registry DB if present
            shadow_rec = ModelVersion.query.filter_by(status="shadow").first()
            if shadow_rec and Path(shadow_rec.default_model_path).exists():
                try:
                    registry.set_shadow_from_record(shadow_rec)
                except Exception:
                    registry.shadow = None

    return flask_app


# Only construct default WSGI app if artifacts exist (keeps CLI tools safe during fresh clones)
app = create_app() if (DEFAULT_MODEL_PATH.exists() and EMI_MODEL_PATH.exists() and METADATA_PATH.exists()) else None

if __name__ == "__main__" and app is not None:
    debug_mode = os.environ.get("FLASK_DEBUG", "0").strip().lower() in {"1", "true", "yes"}
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=debug_mode)
