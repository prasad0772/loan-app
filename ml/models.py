"""SQLAlchemy ORM schema for CrediLens users, customers, decisions, reviews, and governance."""

from __future__ import annotations

from datetime import UTC, datetime

from werkzeug.security import check_password_hash, generate_password_hash

from ml.config import ROLE_APPLICANT
from ml.db import db


def utc_now() -> datetime:
    return datetime.now(UTC)


class User(db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(180), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    full_name = db.Column(db.String(120), nullable=False)
    role = db.Column(db.String(24), nullable=False, default=ROLE_APPLICANT, index=True)
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utc_now)

    applications = db.relationship("Application", backref="owner", lazy=True, foreign_keys="Application.user_id")
    api_keys = db.relationship("ApiKey", backref="owner", lazy=True, cascade="all, delete-orphan")

    def set_password(self, raw_password: str) -> None:
        self.password_hash = generate_password_hash(raw_password, method="scrypt")

    def check_password(self, raw_password: str) -> bool:
        return check_password_hash(self.password_hash, raw_password)

    def to_safe_dict(self) -> dict:
        return {
            "id": self.id,
            "email": self.email,
            "full_name": self.full_name,
            "role": self.role,
            "is_active": self.is_active,
        }


class Customer(db.Model):
    __tablename__ = "customers"

    id = db.Column(db.Integer, primary_key=True)
    pan = db.Column(db.String(10), unique=True, nullable=False, index=True)
    annual_inc = db.Column(db.Float, nullable=False)
    monthly_debt = db.Column(db.Float, nullable=False, default=0.0)
    emp_length = db.Column(db.Float, nullable=False, default=0.0)
    savings = db.Column(db.Float, nullable=False, default=0.0)
    delinq_2yrs = db.Column(db.Integer, nullable=False, default=0)
    pub_rec = db.Column(db.Integer, nullable=False, default=0)
    revol_util = db.Column(db.Float, nullable=False, default=30.0)
    total_acc = db.Column(db.Integer, nullable=False, default=6)
    home_ownership = db.Column(db.String(20), nullable=False, default="RENT")
    purpose = db.Column(db.String(40), nullable=False, default="personal")
    has_existing_loan = db.Column(db.Integer, nullable=False, default=0)
    existing_loan_amount = db.Column(db.Float, nullable=False, default=0.0)
    existing_loan_remaining = db.Column(db.Float, nullable=False, default=0.0)
    existing_loan_emi = db.Column(db.Float, nullable=False, default=0.0)
    existing_loan_tenure = db.Column(db.Integer, nullable=False, default=0)
    updated_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)

    applications = db.relationship("Application", backref="customer", lazy=True)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "pan": self.pan,
            "annual_inc": self.annual_inc,
            "monthly_debt": self.monthly_debt,
            "emp_length": self.emp_length,
            "savings": self.savings,
            "delinq_2yrs": self.delinq_2yrs,
            "pub_rec": self.pub_rec,
            "revol_util": self.revol_util,
            "total_acc": self.total_acc,
            "home_ownership": self.home_ownership,
            "purpose": self.purpose,
            "has_existing_loan": self.has_existing_loan,
            "existing_loan_amount": self.existing_loan_amount,
            "existing_loan_remaining": self.existing_loan_remaining,
            "existing_loan_emi": self.existing_loan_emi,
            "existing_loan_tenure": self.existing_loan_tenure,
        }


class ModelVersion(db.Model):
    __tablename__ = "model_versions"

    version = db.Column(db.String(32), primary_key=True)
    dataset_source = db.Column(db.String(200), nullable=False)
    calibrator_type = db.Column(db.String(32), nullable=False, default="raw")
    status = db.Column(db.String(20), nullable=False, default="archived", index=True)  # active | shadow | archived
    default_model_path = db.Column(db.String(255), nullable=False)
    emi_model_path = db.Column(db.String(255), nullable=False)
    metadata_json = db.Column(db.JSON, nullable=False)
    metrics_json = db.Column(db.JSON, nullable=False)
    promoted_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utc_now)


class Application(db.Model):
    __tablename__ = "applications"

    id = db.Column(db.String(20), primary_key=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utc_now, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True, index=True)
    customer_id = db.Column(db.Integer, db.ForeignKey("customers.id"), nullable=True, index=True)
    pan = db.Column(db.String(10), nullable=True, index=True)

    # Core summary fields for fast filtering / analytics
    decision = db.Column(db.String(64), nullable=False, index=True)
    final_decision = db.Column(db.String(64), nullable=True)
    decision_tone = db.Column(db.String(20), nullable=False)
    workflow_status = db.Column(db.String(32), nullable=False, default="completed", index=True)
    risk_category = db.Column(db.String(20), nullable=False, index=True)
    risk_pct = db.Column(db.Float, nullable=False)
    pd_low_pct = db.Column(db.Float, nullable=True)
    pd_high_pct = db.Column(db.Float, nullable=True)
    requested_loan = db.Column(db.Float, nullable=False)
    recommended_loan = db.Column(db.Float, nullable=False)
    approval_pct = db.Column(db.Float, nullable=False)
    foir_pct = db.Column(db.Float, nullable=False)
    lgd = db.Column(db.Float, nullable=True)
    ead = db.Column(db.Float, nullable=True)
    expected_loss = db.Column(db.Float, nullable=True)
    offered_apr_pct = db.Column(db.Float, nullable=True)
    purpose = db.Column(db.String(40), nullable=True, index=True)
    home_ownership = db.Column(db.String(20), nullable=True)

    # Model governance & shadow scoring
    model_version = db.Column(db.String(32), nullable=False, default="3.0.0")
    shadow_model_version = db.Column(db.String(32), nullable=True)
    shadow_result_json = db.Column(db.JSON, nullable=True)
    assigned_officer_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)

    # Frozen audit payloads
    application_json = db.Column(db.JSON, nullable=False)
    result_json = db.Column(db.JSON, nullable=False)
    explanation_json = db.Column(db.JSON, nullable=False)
    recourse_json = db.Column(db.JSON, nullable=True)

    review_events = db.relationship(
        "ReviewEvent",
        backref="application",
        lazy=True,
        order_by="ReviewEvent.created_at.asc()",
        cascade="all, delete-orphan",
    )

    def to_summary_dict(self) -> dict:
        created_str = self.created_at.strftime("%Y-%m-%d %H:%M:%S UTC") if self.created_at else ""
        return {
            "id": self.id,
            "created_at": created_str,
            "pan": self.pan or "",
            "decision": self.final_decision or self.decision,
            "model_decision": self.decision,
            "decision_tone": self.decision_tone,
            "workflow_status": self.workflow_status,
            "risk_category": self.risk_category,
            "risk_pct": self.risk_pct,
            "pd_low_pct": self.pd_low_pct,
            "pd_high_pct": self.pd_high_pct,
            "requested_loan": self.requested_loan,
            "recommended_loan": self.recommended_loan,
            "approval_pct": self.approval_pct,
            "foir_pct": self.foir_pct,
            "expected_loss": self.expected_loss or 0.0,
            "offered_apr_pct": self.offered_apr_pct,
            "purpose": self.purpose or "",
            "home_ownership": self.home_ownership or "",
            "model_version": self.model_version,
            "user_id": self.user_id,
        }


class ReviewEvent(db.Model):
    __tablename__ = "review_events"

    id = db.Column(db.Integer, primary_key=True)
    application_id = db.Column(db.String(20), db.ForeignKey("applications.id"), nullable=False, index=True)
    reviewer_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    reviewer_name = db.Column(db.String(120), nullable=False, default="System")
    from_status = db.Column(db.String(32), nullable=False)
    to_status = db.Column(db.String(32), nullable=False)
    override_decision = db.Column(db.String(64), nullable=True)
    remark = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utc_now)


class ApiKey(db.Model):
    __tablename__ = "api_keys"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    name = db.Column(db.String(80), nullable=False)
    prefix = db.Column(db.String(16), nullable=False)
    key_hash = db.Column(db.String(64), unique=True, nullable=False, index=True)
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    last_used_at = db.Column(db.DateTime(timezone=True), nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utc_now)


class AuditLog(db.Model):
    __tablename__ = "audit_logs"

    id = db.Column(db.Integer, primary_key=True)
    correlation_id = db.Column(db.String(40), nullable=False, index=True)
    actor_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    action = db.Column(db.String(80), nullable=False, index=True)
    resource_id = db.Column(db.String(64), nullable=True)
    ip_address = db.Column(db.String(64), nullable=True)
    detail = db.Column(db.String(255), nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utc_now)


class BatchRun(db.Model):
    """Persistent storage for bulk CSV underwriting runs (safe across workers & restarts)."""

    __tablename__ = "batch_runs"

    id = db.Column(db.String(24), primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    filename = db.Column(db.String(160), nullable=False, default="upload.csv")
    total_rows = db.Column(db.Integer, nullable=False, default=0)
    error_count = db.Column(db.Integer, nullable=False, default=0)
    committed_to_history = db.Column(db.Boolean, nullable=False, default=False)
    summary_json = db.Column(db.JSON, nullable=False)
    rows_json = db.Column(db.JSON, nullable=False)
    csv_output = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utc_now, index=True)
