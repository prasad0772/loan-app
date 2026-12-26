"""Authentication, registration, session management, JWT issuance, and API key management."""

from __future__ import annotations

from urllib.parse import urlsplit

from flask import Blueprint, abort, current_app, flash, jsonify, redirect, render_template, request, session, url_for

from ml.config import ALL_ROLES, ROLE_ADMIN, ROLE_APPLICANT
from ml.db import db
from ml.models import ApiKey, User
from ml.security import (
    create_api_token,
    generate_api_key,
    get_current_user,
    login_required,
    record_audit_event,
    roles_required,
    verify_csrf,
)

auth_bp = Blueprint("auth", __name__)


def _safe_next_url(raw_next: str | None) -> str:
    if not raw_next:
        return url_for("underwriting.home")
    parts = urlsplit(raw_next)
    if parts.scheme or parts.netloc or not raw_next.startswith("/"):
        return url_for("underwriting.home")
    return raw_next


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if get_current_user() is not None and request.method == "GET":
        return redirect(url_for("underwriting.home"))

    error = None
    next_url = request.args.get("next") or request.form.get("next") or ""
    if request.method == "POST":
        if not verify_csrf():
            return render_template("auth_login.html", error="Session expired. Please retry.", next_url=next_url), 400
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = User.query.filter_by(email=email).first()
        if user is None or not user.is_active or not user.check_password(password):
            error = "Invalid email or password."
            record_audit_event("auth.login_failed", detail=f"email={email}")
            return render_template("auth_login.html", error=error, email=email, next_url=next_url), 401

        session.clear()
        session["user_id"] = user.id
        record_audit_event("auth.login_success", resource_id=str(user.id), actor=user)
        flash(f"Signed in as {user.full_name} ({user.role}).", "success")
        return redirect(_safe_next_url(next_url))

    return render_template("auth_login.html", error=error, next_url=next_url)


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    error = None
    if request.method == "POST":
        if not verify_csrf():
            return render_template("auth_register.html", error="Session expired. Please retry."), 400
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if len(full_name) < 2:
            error = "Please enter your full name."
        elif "@" not in email or "." not in email.split("@")[-1]:
            error = "Please enter a valid email address."
        elif len(password) < 8:
            error = "Password must be at least 8 characters long."
        elif password != confirm:
            error = "Passwords do not match."
        elif User.query.filter_by(email=email).first() is not None:
            error = "An account with this email already exists."

        if error:
            return render_template("auth_register.html", error=error, full_name=full_name, email=email), 400

        # Self-registration always assigns least-privilege APPLICANT role
        user = User(email=email, full_name=full_name, role=ROLE_APPLICANT, is_active=True)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()

        session.clear()
        session["user_id"] = user.id
        record_audit_event("auth.register", resource_id=str(user.id), actor=user)
        flash("Account created. Welcome to CrediLens!", "success")
        return redirect(url_for("underwriting.home"))

    return render_template("auth_register.html", error=error)


@auth_bp.route("/logout", methods=["POST"])
def logout():
    user = get_current_user()
    if verify_csrf() or current_app.config.get("CSRF_ENABLED", True) is False:
        if user:
            record_audit_event("auth.logout", resource_id=str(user.id), actor=user)
        session.clear()
        flash("Signed out safely.", "info")
    return redirect(url_for("auth.login"))


@auth_bp.route("/account/password", methods=["GET", "POST"])
@login_required
def change_password():
    user = get_current_user()
    error = None
    if request.method == "POST":
        if not verify_csrf():
            return render_template("account_password.html", error="Session expired. Please retry."), 400
        current_pw = request.form.get("current_password", "")
        new_pw = request.form.get("new_password", "")
        confirm_pw = request.form.get("confirm_password", "")
        if not user.check_password(current_pw):
            error = "Current password is incorrect."
        elif len(new_pw) < 8:
            error = "New password must be at least 8 characters long."
        elif new_pw != confirm_pw:
            error = "New passwords do not match."
        elif new_pw == current_pw:
            error = "New password must differ from your current password."
        else:
            user.set_password(new_pw)
            db.session.commit()
            # Rotate session to defend against fixation
            session.clear()
            session["user_id"] = user.id
            record_audit_event("auth.password_changed", resource_id=str(user.id), actor=user)
            flash("Password updated successfully.", "success")
            return redirect(url_for("underwriting.home"))
    return render_template("account_password.html", error=error)


@auth_bp.route("/admin/users")
@roles_required(ROLE_ADMIN)
def admin_users():
    users = User.query.order_by(User.created_at.asc()).all()
    return render_template("admin_users.html", users=users, all_roles=ALL_ROLES)


@auth_bp.route("/admin/users/<int:user_id>/update", methods=["POST"])
@roles_required(ROLE_ADMIN)
def admin_update_user(user_id: int):
    if not verify_csrf():
        return redirect(url_for("auth.admin_users"))
    actor = get_current_user()
    target = db.session.get(User, user_id)
    if target is None:
        abort(404)

    new_role = request.form.get("role", target.role).strip()
    is_active = request.form.get("is_active", "1") == "1"

    # Prevent accidental admin self-lockout or self-demotion
    if target.id == actor.id and (new_role != ROLE_ADMIN or not is_active):
        flash("You cannot demote or deactivate your own admin account.", "error")
        return redirect(url_for("auth.admin_users"))
    if new_role not in ALL_ROLES:
        flash("Invalid role selected.", "error")
        return redirect(url_for("auth.admin_users"))

    target.role = new_role
    target.is_active = is_active
    db.session.commit()
    record_audit_event("admin.user_updated", resource_id=str(target.id), detail=f"role={new_role} active={is_active}")
    flash(f"Updated {target.email} ({new_role}, {'active' if is_active else 'disabled'}).", "success")
    return redirect(url_for("auth.admin_users"))


@auth_bp.route("/account/api-keys", methods=["GET", "POST"])
@login_required
def api_keys():
    if not current_app.config.get("ENABLE_API_KEYS", True):
        abort(404)
    user = get_current_user()
    new_key = None
    error = None

    if request.method == "POST":
        if not verify_csrf():
            error = "Invalid session token. Please refresh and try again."
        else:
            name = request.form.get("name", "").strip()
            if not name or len(name) > 60:
                error = "Key name must be 1–60 characters."
            else:
                raw_key, prefix, key_hash = generate_api_key()
                rec = ApiKey(user_id=user.id, name=name, prefix=prefix, key_hash=key_hash, is_active=True)
                db.session.add(rec)
                db.session.commit()
                new_key = raw_key
                record_audit_event("api_key.created", resource_id=str(rec.id), detail=f"name={name}")

    keys = ApiKey.query.filter_by(user_id=user.id).order_by(ApiKey.created_at.desc()).all()
    return render_template("api_keys.html", keys=keys, new_key=new_key, error=error)


@auth_bp.route("/account/api-keys/<int:key_id>/revoke", methods=["POST"])
@login_required
def revoke_api_key(key_id: int):
    if not verify_csrf():
        return redirect(url_for("auth.api_keys"))
    user = get_current_user()
    rec = ApiKey.query.filter_by(id=key_id, user_id=user.id).first()
    if rec:
        rec.is_active = False
        db.session.commit()
        record_audit_event("api_key.revoked", resource_id=str(key_id))
        flash(f"Revoked API key '{rec.name}'.", "info")
    return redirect(url_for("auth.api_keys"))


@auth_bp.route("/api/auth/token", methods=["POST"])
def issue_jwt():
    payload = request.get_json(silent=True) or {}
    email = str(payload.get("email", "")).strip().lower()
    password = str(payload.get("password", ""))
    user = User.query.filter_by(email=email).first()
    if user is None or not user.is_active or not user.check_password(password):
        return jsonify({"error": "Invalid credentials."}), 401
    token = create_api_token(user, expires_hours=8)
    record_audit_event("auth.jwt_issued", resource_id=str(user.id), actor=user)
    # Standard OAuth/JWT token scheme label, not a secret password
    return jsonify(
        {
            "access_token": token,
            "token_type": "Bearer",  # nosec B105
            "expires_in": 28800,
            "user": user.to_safe_dict(),
        }
    )
