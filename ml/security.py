"""Authentication, RBAC, CSRF, JWT, API key, audit logging, and CSV safety helpers."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import UTC, datetime, timedelta
from functools import wraps
from typing import Any

import jwt
from flask import current_app, g, jsonify, redirect, request, session, url_for

from ml.db import db
from ml.models import ApiKey, AuditLog, User


def get_csrf_token() -> str:
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


def verify_csrf() -> bool:
    if current_app.config.get("CSRF_ENABLED", True) is False:
        return True
    expected = session.get("_csrf_token", "")
    submitted = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token", "")
    if not expected or not submitted:
        return False
    return hmac.compare_digest(expected, submitted)


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> tuple[str, str, str]:
    """Return (raw_key, prefix, sha256_hash)."""
    raw = f"cl_live_{secrets.token_urlsafe(24)}"
    prefix = raw[:14]
    return raw, prefix, hash_api_key(raw)


def create_api_token(user: User, expires_hours: int = 8) -> str:
    now = datetime.now(UTC)
    payload = {
        "sub": str(user.id),
        "email": user.email,
        "role": user.role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=expires_hours)).timestamp()),
    }
    return jwt.encode(payload, current_app.config["SECRET_KEY"], algorithm="HS256")


def verify_api_token(token: str) -> User | None:
    try:
        payload = jwt.decode(token, current_app.config["SECRET_KEY"], algorithms=["HS256"])
        user_id = int(payload.get("sub", 0))
    except (jwt.PyJWTError, TypeError, ValueError):
        return None
    return db.session.get(User, user_id)


def get_current_user() -> User | None:
    """Resolve authenticated user via session cookie, X-API-Key, or Bearer JWT."""
    if hasattr(g, "_current_user_loaded"):
        return getattr(g, "current_user", None)

    user: User | None = None

    # 1. API Key header
    raw_key = request.headers.get("X-API-Key", "").strip()
    if raw_key:
        rec = ApiKey.query.filter_by(key_hash=hash_api_key(raw_key), is_active=True).first()
        if rec:
            rec.last_used_at = datetime.now(UTC)
            db.session.commit()
            user = db.session.get(User, rec.user_id)
            g.auth_method = "api_key"

    # 2. Bearer JWT header
    if user is None:
        auth_header = request.headers.get("Authorization", "").strip()
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
            user = verify_api_token(token)
            if user:
                g.auth_method = "jwt"

    # 3. Signed session cookie
    if user is None:
        uid = session.get("user_id")
        if uid is not None:
            user = db.session.get(User, int(uid))
            if user and not user.is_active:
                user = None
            elif user:
                g.auth_method = "session"

    g.current_user = user
    g._current_user_loaded = True
    return user


def _is_api_request() -> bool:
    return request.path.startswith("/api/") or request.accept_mimetypes.best == "application/json"


def login_required(fn):
    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any):
        user = get_current_user()
        if user is None:
            if _is_api_request():
                return jsonify({"error": "Authentication required."}), 401
            return redirect(url_for("auth.login", next=request.full_path.rstrip("?")))
        return fn(*args, **kwargs)

    return wrapper


def roles_required(*allowed_roles: str):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any):
            user = get_current_user()
            if user is None:
                if _is_api_request():
                    return jsonify({"error": "Authentication required."}), 401
                return redirect(url_for("auth.login", next=request.full_path.rstrip("?")))
            if user.role not in allowed_roles:
                if _is_api_request():
                    return jsonify({"error": "Insufficient permissions for this resource."}), 403
                return current_app.response_class(
                    response=current_app.jinja_env.get_template("error.html").render(
                        code=403,
                        message=f"Access denied. This page requires role: {', '.join(allowed_roles)}.",
                        app_name="CrediLens",
                        current_user=user,
                        csrf_token=get_csrf_token,
                        csp_nonce=lambda: getattr(g, "csp_nonce", ""),
                    ),
                    status=403,
                    mimetype="text/html",
                )
            return fn(*args, **kwargs)

        return wrapper

    return decorator


def record_audit_event(
    action: str, resource_id: str | None = None, detail: str = "", actor: User | None = None
) -> None:
    """Persist a lightweight immutable audit trail row (best-effort)."""
    try:
        user = actor or get_current_user()
        evt = AuditLog(
            correlation_id=getattr(g, "correlation_id", "local"),
            actor_id=user.id if user else None,
            action=action[:80],
            resource_id=resource_id[:64] if resource_id else None,
            ip_address=(request.remote_addr or "")[:64],
            detail=detail[:255],
        )
        db.session.add(evt)
        db.session.commit()
    except Exception:
        db.session.rollback()


def csv_safe_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula injection by prefixing risky leading characters."""
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{value}"
    return value
