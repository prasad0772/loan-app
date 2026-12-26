"""Customer directory CRUD routes (Officer & Admin roles)."""

from __future__ import annotations

from flask import Blueprint, abort, flash, redirect, render_template, request, url_for

from ml.config import (
    HOME_OWNERSHIP_CATEGORIES,
    HOME_OWNERSHIP_LABELS,
    PURPOSE_CATEGORIES,
    PURPOSE_LABELS,
    ROLE_ADMIN,
    ROLE_OFFICER,
)
from ml.db import db
from ml.features import ValidationError, validate_pan
from ml.models import Customer
from ml.security import record_audit_event, roles_required, verify_csrf

customers_bp = Blueprint("customers", __name__, url_prefix="/customers")


def _parse_customer_form(form) -> dict:
    pan = validate_pan(form.get("pan"))
    annual_inc = float(form.get("annual_inc", 0))
    monthly_debt = float(form.get("monthly_debt", 0))
    emp_length = float(form.get("emp_length", 0))
    savings = float(form.get("savings", 0))
    delinq_2yrs = int(float(form.get("delinq_2yrs", 0)))
    pub_rec = int(float(form.get("pub_rec", 0)))
    revol_util = float(form.get("revol_util", 30))
    total_acc = int(float(form.get("total_acc", 6)))
    home_ownership = str(form.get("home_ownership", "RENT")).upper()
    purpose = str(form.get("purpose", "personal")).lower()
    has_existing = 1 if str(form.get("has_existing_loan", "no")).lower() in {"yes", "1", "true"} else 0

    if annual_inc < 100_000:
        raise ValidationError("Annual income must be at least ₹ 1,00,000.")
    if monthly_debt < 0 or savings < 0 or emp_length < 0 or emp_length > 33:
        raise ValidationError("Invalid financial or employment range.")
    if home_ownership not in HOME_OWNERSHIP_CATEGORIES:
        raise ValidationError("Invalid home ownership category.")
    if purpose not in PURPOSE_CATEGORIES:
        raise ValidationError("Invalid loan purpose category.")

    ex_amt = float(form.get("existing_loan_amount", 0) or 0) if has_existing else 0.0
    ex_rem = float(form.get("existing_loan_remaining", 0) or 0) if has_existing else 0.0
    ex_emi = float(form.get("existing_loan_emi", 0) or 0) if has_existing else 0.0
    ex_ten = int(float(form.get("existing_loan_tenure", 0) or 0)) if has_existing else 0
    if has_existing and (ex_amt <= 0 or ex_rem <= 0 or ex_rem > ex_amt or ex_emi <= 0 or ex_ten <= 0):
        raise ValidationError("Existing loan fields must be valid positive values with remaining ≤ original.")

    return {
        "pan": pan,
        "annual_inc": annual_inc,
        "monthly_debt": monthly_debt,
        "emp_length": emp_length,
        "savings": savings,
        "delinq_2yrs": max(0, delinq_2yrs),
        "pub_rec": max(0, pub_rec),
        "revol_util": min(100.0, max(0.0, revol_util)),
        "total_acc": min(60, max(1, total_acc)),
        "home_ownership": home_ownership,
        "purpose": purpose,
        "has_existing_loan": has_existing,
        "existing_loan_amount": ex_amt,
        "existing_loan_remaining": ex_rem,
        "existing_loan_emi": ex_emi,
        "existing_loan_tenure": ex_ten,
    }


@customers_bp.route("")
@roles_required(ROLE_OFFICER, ROLE_ADMIN)
def list_customers():
    q = request.args.get("q", "").strip().upper()
    query = Customer.query
    if q:
        query = query.filter(Customer.pan.like(f"%{q}%"))
    items = query.order_by(Customer.updated_at.desc()).limit(200).all()
    return render_template(
        "customers.html",
        customers=items,
        q=q,
        home_categories=[(c, HOME_OWNERSHIP_LABELS[c]) for c in HOME_OWNERSHIP_CATEGORIES],
        purpose_categories=[(c, PURPOSE_LABELS[c]) for c in PURPOSE_CATEGORIES],
    )


@customers_bp.route("/save", methods=["POST"])
@roles_required(ROLE_OFFICER, ROLE_ADMIN)
def save_customer():
    if not verify_csrf():
        flash("Invalid form token.", "error")
        return redirect(url_for("customers.list_customers"))
    try:
        data = _parse_customer_form(request.form)
    except (ValidationError, ValueError) as exc:
        flash(str(exc), "error")
        return redirect(url_for("customers.list_customers"))

    cust_id = request.form.get("customer_id", "").strip()
    if cust_id.isdigit():
        rec = db.session.get(Customer, int(cust_id))
        if rec is None:
            flash("Customer not found.", "error")
            return redirect(url_for("customers.list_customers"))
        for k, v in data.items():
            setattr(rec, k, v)
        db.session.commit()
        record_audit_event("customer.updated", resource_id=rec.pan)
        flash(f"Updated customer {rec.pan}.", "success")
    else:
        if Customer.query.filter_by(pan=data["pan"]).first():
            flash(f"PAN {data['pan']} already exists in the directory.", "error")
            return redirect(url_for("customers.list_customers"))
        rec = Customer(**data)
        db.session.add(rec)
        db.session.commit()
        record_audit_event("customer.created", resource_id=rec.pan)
        flash(f"Added customer {rec.pan}.", "success")
    return redirect(url_for("customers.list_customers"))


@customers_bp.route("/<int:cust_id>/applications")
@roles_required(ROLE_OFFICER, ROLE_ADMIN)
def customer_applications(cust_id: int):
    rec = db.session.get(Customer, cust_id)
    if rec is None:
        abort(404)
    apps = sorted(rec.applications, key=lambda a: a.created_at, reverse=True)
    return render_template("customer_applications.html", customer=rec, apps=apps)


@customers_bp.route("/<int:cust_id>/delete", methods=["POST"])
@roles_required(ROLE_ADMIN)
def delete_customer(cust_id: int):
    if not verify_csrf():
        return redirect(url_for("customers.list_customers"))
    rec = db.session.get(Customer, cust_id)
    if rec:
        pan = rec.pan
        db.session.delete(rec)
        db.session.commit()
        record_audit_event("customer.deleted", resource_id=pan)
        flash(f"Deleted customer {pan}.", "info")
    return redirect(url_for("customers.list_customers"))
