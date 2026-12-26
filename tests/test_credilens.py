"""Comprehensive v3.0 test suite for CrediLens: ML, finance, pricing, conformal, fairness,
drift, recourse, Auth/RBAC, CSRF, officer workflow, batch CSV, PDF, parser, API, and latency."""

from __future__ import annotations

import io
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shap
import xgboost as xgb

from app import create_app
from ml.config import (
    AFFORDABLE_EMI_FEATURES,
    BASE_INTEREST_RATE,
    RISK_LOW_MAX,
    RISK_MEDIUM_MAX,
    RISK_REJECT_THRESHOLD,
)
from ml.decision_engine import classify_risk_tier, evaluate_application
from ml.drift import build_reference_baseline, evaluate_drift
from ml.explain import explain_prediction
from ml.fairness import run_fairness_audit
from ml.features import (
    ValidationError,
    build_feature_matrix,
    format_inr,
    validate_application_input,
    validate_pan,
)
from ml.finance import (
    build_amortization_summary,
    calculate_loan_amount,
    calculate_repayment_months,
    calculate_required_emi,
    conservative_projected_annual_income,
)
from ml.models import ApiKey, Application, BatchRun, Customer
from ml.pricing import compute_expected_loss_and_pricing
from ml.recourse import IMMUTABLE_FEATURES, generate_counterfactual_recourse
from ml.security import csv_safe_cell
from ml.uncertainty import (
    compute_conformal_emi_quantile,
    compute_conformal_pd_interval,
    compute_emi_interval,
    compute_mondrian_pd_bins,
)
from services import doc_parser
from services.batch import score_batch_csv
from services.doc_parser import extract_fields_from_pdf


def _sample_payload(**overrides):
    base = {
        "pan": "QWERT1357P",
        "loan_amnt": 500_000,
        "installment": 12_000,
        "annual_inc": 1_100_000,
        "monthly_debt": 8_000,
        "emp_length": 7,
        "savings": 350_000,
        "collateral": 1,
        "delinq_2yrs": 0,
        "pub_rec": 0,
        "revol_util": 24,
        "total_acc": 9,
        "home_ownership": "OWN",
        "purpose": "home_improvement",
        "has_existing_loan": "no",
    }
    base.update(overrides)
    return base


def _login(client, email: str, password: str):
    return client.post("/login", data={"email": email, "password": password}, follow_redirects=False)


@pytest.fixture
def app_instance(tmp_path: Path, monkeypatch):
    # Ensure tests pass cleanly even on a fresh clone with NO .env file (e.g., CI)
    monkeypatch.setenv("CREDILENS_ADMIN_EMAIL", "admin@credilens.local")
    monkeypatch.setenv("CREDILENS_ADMIN_PASS", "Admin@12345")
    monkeypatch.setenv("CREDILENS_OFFICER_EMAIL", "officer@credilens.local")
    monkeypatch.setenv("CREDILENS_OFFICER_PASS", "Officer@12345")
    monkeypatch.setenv("CREDILENS_APPLICANT_EMAIL", "applicant@credilens.local")
    monkeypatch.setenv("CREDILENS_APPLICANT_PASS", "Applicant@12345")
    monkeypatch.setenv("ENABLE_API_DOCS", "1")
    monkeypatch.setenv("ENABLE_API_KEYS", "1")
    monkeypatch.setenv("ENABLE_MODEL_ADMIN", "1")
    return create_app(
        history_db_path=tmp_path / "test_v3.db", testing=True, csrf_enabled=False, rate_limit_enabled=False
    )


@pytest.fixture
def client(app_instance):
    return app_instance.test_client()


# ------------------------------------------------------------------
# Financial math, Pricing, Conformal, Fairness & Drift unit tests
# ------------------------------------------------------------------


def test_emi_roundtrip_and_amortization():
    emi = calculate_required_emi(750_000.0, BASE_INTEREST_RATE, 84)
    assert math.isclose(750_000.0, calculate_loan_amount(emi, BASE_INTEREST_RATE, 84), rel_tol=1e-6)
    assert calculate_repayment_months(1_000_000.0, 500.0, BASE_INTEREST_RATE) is None
    assert calculate_repayment_months(600_000.0, calculate_required_emi(600_000.0, BASE_INTEREST_RATE, 60)) == 60
    summary = build_amortization_summary(500_000.0, BASE_INTEREST_RATE, 60)
    assert summary["schedule"][-1]["ending_balance"] == 0.0
    assert conservative_projected_annual_income(600_000.0, 33) < 600_000.0 * 1.15
    assert format_inr(12_34_567) == "₹ 12,34,567"


def test_expected_loss_and_risk_based_pricing():
    unsecured = compute_expected_loss_and_pricing({"collateral": 0, "home_ownership": "RENT"}, 0.25, 500_000.0, 2.0)
    secured = compute_expected_loss_and_pricing({"collateral": 1, "home_ownership": "OWN"}, 0.25, 500_000.0, 8.0)
    assert secured["lgd"] < unsecured["lgd"]
    assert secured["expected_loss"] < unsecured["expected_loss"]
    assert secured["offered_apr_pct"] < unsecured["offered_apr_pct"]
    assert math.isclose(unsecured["expected_loss"], 0.25 * unsecured["lgd"] * 500_000.0, abs_tol=1.0)


def test_conformal_emi_interval():
    rng = np.random.default_rng(7)
    y_true = rng.normal(15_000, 1_500, size=400)
    y_pred = np.full(400, 15_000.0)
    q = compute_conformal_emi_quantile(y_true, y_pred, alpha=0.10)
    band = compute_emi_interval(15_000.0, q)
    assert band["emi_low"] < 15_000.0 < band["emi_high"]


def test_fairness_and_drift_modules():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "purpose": rng.choice(["personal", "vehicle"], 200),
            "home_ownership": rng.choice(["OWN", "RENT"], 200),
            "emp_length": rng.uniform(0, 12, 200),
            "annual_inc": rng.normal(800_000, 150_000, 200),
            "loan_amnt": rng.normal(500_000, 100_000, 200),
            "installment": rng.normal(12_000, 2_500, 200),
            "foir_ratio": rng.uniform(0.2, 0.55, 200),
            "dti_ratio": rng.uniform(0.05, 0.3, 200),
            "revol_util": rng.uniform(10, 60, 200),
            "savings_months": rng.uniform(1, 10, 200),
        }
    )
    y = rng.integers(0, 2, 200)
    p = rng.uniform(0.1, 0.6, 200)
    rep = run_fairness_audit(df, y, p, threshold=0.40)
    assert len(rep["audits"]) == 3

    baseline = build_reference_baseline(df)
    assert evaluate_drift(baseline, df.head(5))["status"] == "insufficient_data"
    assert evaluate_drift(baseline, df)["status"] == "stable"

    shifted = df.copy()
    shifted["foir_ratio"] = shifted["foir_ratio"] + 0.45
    assert evaluate_drift(baseline, shifted)["status"] in ("warning", "drift")


def test_validation_and_leak_free_schema():
    for bad in ("nan", "inf", "-inf"):
        with pytest.raises(ValidationError):
            validate_application_input(_sample_payload(loan_amnt=bad))
    with pytest.raises(ValidationError):
        validate_application_input(_sample_payload(collateral=2))
    with pytest.raises(ValidationError):
        validate_pan("BADPAN")
    forbidden = {"loan_amnt", "installment", "foir_ratio", "current_emi_ratio", "loan_to_income", "disposable_income"}
    assert forbidden.isdisjoint(set(AFFORDABLE_EMI_FEATURES))
    assert csv_safe_cell("=CMD|calc") == "'=CMD|calc"


def test_decision_invariants_and_risk_tiers():
    assert classify_risk_tier(RISK_LOW_MAX - 1e-4) == "Low"
    assert classify_risk_tier(RISK_MEDIUM_MAX) == "High"
    assert classify_risk_tier(RISK_REJECT_THRESHOLD) == "Very High"
    app_data = validate_application_input(_sample_payload())
    res = evaluate_application(app_data, 0.72, 18_000.0)
    assert res["decision"] == "Rejected"
    assert res["recommended_loan"] == 0.0
    assert res["approval_percentage"] == 0.0
    assert len(res["adverse_action_codes"]) >= 1


# ------------------------------------------------------------------
# SHAP Parity, Recourse & Latency Benchmark
# ------------------------------------------------------------------


def test_treeshap_parity_recourse_and_latency(app_instance):
    models = app_instance.extensions["models"]
    risky = validate_application_input(
        _sample_payload(
            annual_inc=350_000, monthly_debt=10_000, savings=15_000, revol_util=82, collateral=0, delinq_2yrs=1
        )
    )
    X = build_feature_matrix(risky, feature_names=models.default_features)
    exp = explain_prediction(models.default_booster, X, models.platt_coef, models.platt_intercept)
    assert exp["additivity_error"] < 1e-4

    lib_vals = np.asarray(shap.TreeExplainer(models.default_booster).shap_values(X))[0] * models.platt_coef
    nat_vals = (
        models.default_booster.predict(xgb.DMatrix(X, feature_names=list(models.default_features)), pred_contribs=True)[
            0, :-1
        ]
        * models.platt_coef
    )
    assert np.max(np.abs(lib_vals - nat_vals)) < 1e-4

    base_res, _ = models.score(risky)
    paths = generate_counterfactual_recourse(risky, base_res, models.score, max_suggestions=3)
    assert len(paths) >= 1
    assert all(p["new_pd_pct"] <= base_res["risk_pct"] for p in paths)
    for col in IMMUTABLE_FEATURES:
        assert all(col not in p["scenario_overrides"] for p in paths)

    # Latency benchmark: p95 single scoring + exact TreeSHAP < 150ms
    timings = []
    for _ in range(15):
        t0 = time.perf_counter()
        models.score(risky)
        timings.append((time.perf_counter() - t0) * 1000.0)
    assert np.percentile(timings, 95) < 150.0


# ------------------------------------------------------------------
# Auth, RBAC, CSRF, API Keys, JWT & Officer Workflow
# ------------------------------------------------------------------


def test_auth_rbac_jwt_and_api_keys(client, app_instance):
    # Unauthenticated requests blocked / redirected
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/metrics").status_code == 401
    assert client.get("/").status_code == 302

    # JWT token issuance
    tok_resp = client.post(
        "/api/auth/token", json={"email": "applicant@credilens.local", "password": "Applicant@12345"}
    )
    assert tok_resp.status_code == 200
    jwt_token = tok_resp.get_json()["access_token"]
    assert client.get("/api/metrics", headers={"Authorization": f"Bearer {jwt_token}"}).status_code == 200
    assert client.get("/api/portfolio", headers={"Authorization": f"Bearer {jwt_token}"}).status_code == 403

    # Applicant login & RBAC denial on officer/admin pages
    assert _login(client, "applicant@credilens.local", "Applicant@12345").status_code == 302
    assert client.get("/officer/queue").status_code == 403
    assert client.get("/batch").status_code == 403
    assert client.get("/admin/models").status_code == 403

    # API key creation + auth + revocation
    resp = client.post("/account/api-keys", data={"name": "TestKey"})
    assert resp.status_code == 200
    m = re.search(r"(cl_live_[A-Za-z0-9_-]+)", resp.get_data(as_text=True))
    assert m is not None
    raw_key = m.group(1)
    client.post("/logout")
    assert client.get("/api/metrics", headers={"X-API-Key": raw_key}).status_code == 200

    with app_instance.app_context():
        k = ApiKey.query.filter_by(name="TestKey").first()
        k.is_active = False
        from ml.db import db

        db.session.commit()
    assert client.get("/api/metrics", headers={"X-API-Key": raw_key}).status_code == 401


def test_csrf_protection_enforced(tmp_path: Path):
    strict_app = create_app(
        history_db_path=tmp_path / "csrf.db", testing=False, csrf_enabled=True, rate_limit_enabled=False
    )
    c = strict_app.test_client()
    r = c.post("/login", data={"email": "admin@credilens.local", "password": "Admin@12345"})
    assert r.status_code == 400


def test_end_to_end_whatif_pdf_compare_officer_and_models(client, app_instance):
    _login(client, "admin@credilens.local", "Admin@12345")

    # Live What-If with save_history: false does NOT add DB rows
    with app_instance.app_context():
        before = Application.query.count()
    wi = client.post("/api/predict", json={**_sample_payload(), "save_history": False})
    assert wi.status_code == 200
    with app_instance.app_context():
        assert Application.query.count() == before

    # Saved prediction + PDF download + Compare + Officer override timeline
    saved = client.post(
        "/api/predict", json=_sample_payload(pan="LMNOP4321Z", collateral=0, delinq_2yrs=1, revol_util=68)
    )
    assert saved.status_code == 200
    rec_id = saved.get_json()["decision_id"]

    assert client.get(f"/history/{rec_id}").status_code == 200
    pdf_resp = client.get(f"/history/{rec_id}/report.pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.data.startswith(b"%PDF")

    assert client.get(f"/compare?preset_for={rec_id}").status_code == 200
    assert client.get("/model-insights").status_code == 200
    assert client.get("/portfolio").status_code == 200
    assert client.get("/admin/models").status_code == 200
    assert client.get("/customers").status_code == 200
    assert client.get("/api/openapi.json").status_code == 200
    assert client.get("/api/docs").status_code == 200

    rev = client.post(
        f"/officer/review/{rec_id}",
        data={"action": "approve_conditions", "remark": "Verified collateral deed offline."},
        follow_redirects=True,
    )
    assert rev.status_code == 200
    assert "Verified collateral deed offline." in rev.get_data(as_text=True)

    # Customer count seeded from CSV
    with app_instance.app_context():
        assert Customer.query.count() == 75


def test_batch_csv_and_salary_slip_pdf_parser(client, app_instance):
    models = app_instance.extensions["models"]
    csv_text = (
        "pan,loan_amnt,installment,annual_inc,monthly_debt,emp_length,savings,collateral,delinq_2yrs,pub_rec,revol_util,total_acc,home_ownership,purpose,has_existing_loan,existing_loan_amount,existing_loan_remaining,existing_loan_emi,existing_loan_tenure\n"
        "QWERT1357P,500000,12000,1100000,8000,7,350000,1,0,0,24,9,OWN,home_improvement,no,0,0,0,0\n"
        "BADROW, -100, 5000, 500000, 0, 2, 10000, 0, 0, 0, 30, 5, RENT, personal, no, 0, 0, 0, 0\n"
    )
    out = score_batch_csv(csv_text, models)
    assert out["summary"]["total"] == 1
    assert out["summary"]["error_count"] == 1
    assert "Top 3 SHAP Drivers" in out["csv_output"]

    _login(client, "officer@credilens.local", "Officer@12345")
    up = client.post(
        "/batch", data={"csv_file": (io.BytesIO(csv_text.encode()), "test.csv")}, content_type="multipart/form-data"
    )
    assert up.status_code == 200
    with app_instance.app_context():
        run = BatchRun.query.order_by(BatchRun.created_at.desc()).first()
        assert run is not None
        bid = run.id
    dl = client.get(f"/batch/{bid}/download.csv")
    assert dl.status_code == 200

    sample_pdf = Path("data/sample_docs/sample_salary_strong.pdf")
    if sample_pdf.exists():
        parsed = extract_fields_from_pdf(sample_pdf.read_bytes())
        assert parsed["extracted"]["pan"] == "QWERT1357P"
        assert parsed["extracted"]["annual_inc"] == 1_100_000.0


def test_i18n_en_hi_keys_match():
    js = Path("static/i18n.js").read_text(encoding="utf-8")
    en_block = js.split("en: {")[1].split("},")[0]
    hi_block = js.split("hi: {")[1].split("},")[0]
    en_keys = set(re.findall(r"^\s*([a-z_]+):", en_block, flags=re.M))
    hi_keys = set(re.findall(r"^\s*([a-z_]+):", hi_block, flags=re.M))
    assert en_keys == hi_keys
    assert len(en_keys) >= 25


def test_applicant_isolation_and_strict_csp_nonce(client):
    client.post(
        "/register",
        data={
            "full_name": "Alice",
            "email": "alice@example.com",
            "password": "Password123!",
            "confirm_password": "Password123!",
        },
    )
    resp = client.post("/api/predict", json=_sample_payload())
    alice_id = resp.get_json()["decision_id"]

    page = client.get("/")
    csp = page.headers.get("Content-Security-Policy", "")
    script_src = next((p.strip() for p in csp.split(";") if p.strip().startswith("script-src")), "")
    assert "'nonce-" in script_src
    assert "'unsafe-inline'" not in script_src

    client.post("/logout")
    _login(client, "applicant@credilens.local", "Applicant@12345")
    assert client.get(f"/history/{alice_id}").status_code == 403
    assert client.get(f"/history/{alice_id}/report.pdf").status_code == 403


def test_customer_edit_applications_password_and_admin_users(client, app_instance):
    _login(client, "admin@credilens.local", "Admin@12345")

    client.post(
        "/customers/save",
        data={
            "pan": "NEWPN9999X",
            "annual_inc": "900000",
            "monthly_debt": "5000",
            "emp_length": "4",
            "savings": "120000",
            "revol_util": "25",
            "home_ownership": "OWN",
            "purpose": "personal",
            "delinq_2yrs": "0",
            "pub_rec": "0",
            "total_acc": "5",
            "has_existing_loan": "no",
        },
    )
    with app_instance.app_context():
        cust = Customer.query.filter_by(pan="NEWPN9999X").first()
        assert cust is not None
        cid = cust.id

    client.post(
        "/customers/save",
        data={
            "customer_id": str(cid),
            "pan": "NEWPN9999X",
            "annual_inc": "1200000",
            "monthly_debt": "5000",
            "emp_length": "5",
            "savings": "200000",
            "revol_util": "20",
            "home_ownership": "OWN",
            "purpose": "vehicle",
            "delinq_2yrs": "0",
            "pub_rec": "0",
            "total_acc": "6",
            "has_existing_loan": "no",
        },
    )
    with app_instance.app_context():
        assert Customer.query.filter_by(pan="NEWPN9999X").first().annual_inc == 1_200_000.0
    assert client.get(f"/customers/{cid}/applications").status_code == 200
    client.post(f"/customers/{cid}/delete")
    with app_instance.app_context():
        assert Customer.query.filter_by(pan="NEWPN9999X").first() is None

    assert client.get("/admin/users").status_code == 200
    resp = client.post("/admin/users/1/update", data={"role": "applicant", "is_active": "0"}, follow_redirects=True)
    assert b"cannot demote or deactivate" in resp.data

    r = client.post(
        "/account/password",
        data={
            "current_password": "Admin@12345",
            "new_password": "NewAdmin@54321",
            "confirm_password": "NewAdmin@54321",
        },
        follow_redirects=False,
    )
    assert r.status_code == 302
    client.post("/logout")
    assert _login(client, "admin@credilens.local", "Admin@12345").status_code == 401
    assert _login(client, "admin@credilens.local", "NewAdmin@54321").status_code == 302


def test_batch_db_persistence_and_commit_to_history(client, app_instance):
    _login(client, "officer@credilens.local", "Officer@12345")
    csv_text = (
        "pan,loan_amnt,installment,annual_inc,monthly_debt,emp_length,savings,collateral,delinq_2yrs,pub_rec,revol_util,total_acc,home_ownership,purpose,has_existing_loan,existing_loan_amount,existing_loan_remaining,existing_loan_emi,existing_loan_tenure\n"
        "QWERT1357P,500000,12000,1100000,8000,7,350000,1,0,0,24,9,OWN,home_improvement,no,0,0,0,0\n"
    )
    client.post(
        "/batch",
        data={"csv_file": (io.BytesIO(csv_text.encode()), "persist.csv")},
        content_type="multipart/form-data",
    )
    with app_instance.app_context():
        run = BatchRun.query.order_by(BatchRun.created_at.desc()).first()
        assert run is not None
        assert run.committed_to_history is False
        bid = run.id
        before = Application.query.count()

    assert client.get(f"/batch/{bid}/download.csv").status_code == 200
    assert client.post(f"/batch/{bid}/commit").status_code == 302
    with app_instance.app_context():
        assert Application.query.count() == before + 1
        assert BatchRun.query.filter_by(id=bid).first().committed_to_history is True


def test_feature_flags_rate_limit_ocr_and_mondrian_conformal(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ENABLE_API_DOCS", "0")
    monkeypatch.setenv("ENABLE_API_KEYS", "0")
    monkeypatch.setenv("ENABLE_MODEL_ADMIN", "0")
    monkeypatch.setenv("CREDILENS_ADMIN_EMAIL", "admin@credilens.local")
    monkeypatch.setenv("CREDILENS_ADMIN_PASS", "Admin@12345")

    flagged = create_app(
        history_db_path=tmp_path / "flags.db", testing=True, csrf_enabled=False, rate_limit_enabled=True
    )
    flagged.view_functions["api.api_health"] = flagged.extensions["limiter"].limit("2 per minute")(
        flagged.view_functions["api.api_health"]
    )
    fc = flagged.test_client()
    assert fc.get("/api/docs").status_code == 404
    assert fc.get("/api/openapi.json").status_code == 404
    _login(fc, "admin@credilens.local", "Admin@12345")
    assert fc.get("/account/api-keys").status_code == 404
    assert fc.get("/admin/models").status_code == 404

    assert fc.get("/api/health").status_code == 200
    assert fc.get("/api/health").status_code == 200
    assert fc.get("/api/health").status_code == 429

    monkeypatch.setattr(doc_parser, "ocr_available", lambda: True)
    monkeypatch.setattr(
        doc_parser,
        "_extract_text_via_ocr",
        lambda _b: "PAN: ABCDE1234F\nAnnual Income: INR 8,40,000\nClosing Balance: INR 2,10,000",
    )
    blank_pdf = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF"
    monkeypatch.setattr(doc_parser, "PdfReader", lambda _s: type("R", (), {"pages": []})())
    ocr_res = extract_fields_from_pdf(blank_pdf)
    assert ocr_res["ocr_used"] is True
    assert ocr_res["extracted"]["pan"] == "ABCDE1234F"
    assert ocr_res["extracted"]["annual_inc"] == 840_000.0

    rng = np.random.default_rng(1)
    p = rng.uniform(0.0, 1.0, 1000)
    y = (rng.random(1000) < p).astype(int)
    bins = compute_mondrian_pd_bins(y, p, alpha=0.10, n_bins=5)
    low_band = compute_conformal_pd_interval(0.04, 0.56, mondrian_bins=bins)
    assert low_band["half_width_pct"] < 35.0
