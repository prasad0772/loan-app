# CrediLens System Architecture

This document describes the production architecture, data model, ML/XAI pipeline, underwriting decision logic, security model, and known architectural limitations of **CrediLens v3.0**.

---

## 1. High-Level System Architecture

```mermaid
flowchart LR
    U["Browser (EN / HI · Dark Mode)"] --> BP["Flask Blueprints<br/>routes/auth · underwriting · customers · officer · batch · insights · api"]
    API["External Client<br/>(Bearer JWT / X-API-Key)"] --> BP
    BP --> SEC["Security & Observability<br/>RBAC · CSRF · Flask-Limiter · X-Correlation-ID JSON Logs"]
    SEC --> SVC["Services Layer<br/>pdf_report · doc_parser · batch · analytics"]
    SEC --> ML["ml/ Core Package<br/>features · finance · pricing · explain · uncertainty · recourse · fairness · drift"]
    ML --> REG["ModelRegistry (ml/registry.py)<br/>active v3.0.0 .ubj + shadow v2.0.0 .ubj"]
    SVC --> DB["SQLAlchemy ORM + Alembic<br/>SQLite (local) / PostgreSQL (DATABASE_URL)"]
    OFF["Offline Trainer (train.py)<br/>Optuna · Auto-Cal · German Credit · Conformal · Fairness · Drift Baseline"] --> REG
    ENV[".env / Host Env Vars<br/>SECRET_KEY · CREDILENS_* · DATABASE_URL"] --> BP
```

### Runtime Separation
- **Web / Serving Layer (`app.py`, `routes/`):** Thin HTTP controllers enforcing auth, RBAC, CSRF, rate limits, and response formatting.
- **Domain & ML Core (`ml/`):** Pure, framework-agnostic Python modules shared identically by `train.py` and online inference — guaranteeing **zero train–serve skew**.
- **Operational Services (`services/`):** ReportLab PDF generation, in-memory `pypdf` document extraction, vectorized bulk CSV underwriting, and portfolio analytics.
- **Presentation (`templates/`, `static/`):** Offline-first Jinja2 templates, CSS variables (`[data-theme="dark"]`), pure SVG charts (`charts.js`), live What-If (`whatif.js`), EN/HI i18n (`i18n.js`), and UX helpers (`ux.js`). Zero external CDN dependencies.

---

## 2. Database Entity-Relationship Diagram

Managed via SQLAlchemy (`ml/models.py`) and Flask-Migrate/Alembic (`migrations/`). Local development defaults to `data/loan_history.db` (falling back to `/tmp/credilens_v3.db` on read-only serverless hosts); production uses `DATABASE_URL` (PostgreSQL).

```mermaid
erDiagram
    USERS ||--o{ APPLICATIONS : "owns"
    USERS ||--o{ REVIEW_EVENTS : "records"
    USERS ||--o{ API_KEYS : "manages"
    USERS ||--o{ AUDIT_LOGS : "triggers"
    USERS ||--o{ BATCH_RUNS : "uploads"
    CUSTOMERS ||--o{ APPLICATIONS : "linked via PAN"
    APPLICATIONS ||--o{ REVIEW_EVENTS : "status timeline"

    BATCH_RUNS {
        string id PK
        int user_id FK
        string filename
        int total_rows
        int error_count
        bool committed_to_history
        json summary_json
        json rows_json
        text csv_output
        datetime created_at
    }

    USERS {
        int id PK
        string email UK
        string password_hash
        string full_name
        string role
        bool is_active
        datetime created_at
    }
    CUSTOMERS {
        int id PK
        string pan UK
        float annual_inc
        float monthly_debt
        float emp_length
        float savings
        int delinq_2yrs
        int pub_rec
        float revol_util
        int total_acc
        string home_ownership
        string purpose
        int has_existing_loan
        float existing_loan_amount
        float existing_loan_remaining
        float existing_loan_emi
        int existing_loan_tenure
        datetime updated_at
    }
    APPLICATIONS {
        string id PK
        int user_id FK
        int customer_id FK
        string pan
        string decision
        string final_decision
        string decision_tone
        string workflow_status
        string risk_category
        float risk_pct
        float pd_low_pct
        float pd_high_pct
        float requested_loan
        float recommended_loan
        float approval_pct
        float foir_pct
        float lgd
        float ead
        float expected_loss
        float offered_apr_pct
        string model_version
        string shadow_model_version
        json shadow_result_json
        json application_json
        json result_json
        json explanation_json
        json recourse_json
        datetime created_at
    }
    REVIEW_EVENTS {
        int id PK
        string application_id FK
        int reviewer_id FK
        string reviewer_name
        string from_status
        string to_status
        string override_decision
        text remark
        datetime created_at
    }
    MODEL_VERSIONS {
        string version PK
        string dataset_source
        string calibrator_type
        string status
        string default_model_path
        string emi_model_path
        json metadata_json
        json metrics_json
        datetime promoted_at
    }
    API_KEYS {
        int id PK
        int user_id FK
        string name
        string prefix
        string key_hash UK
        bool is_active
        datetime last_used_at
        datetime created_at
    }
    AUDIT_LOGS {
        int id PK
        string correlation_id
        int actor_id FK
        string action
        string resource_id
        string ip_address
        string detail
        datetime created_at
    }
```

---

## 3. ML Training, Calibration & Explainability Pipeline

```mermaid
flowchart TD
    D["INR-Calibrated Dataset<br/>(N=25,000 · seed=42 · nonlinear interactions)<br/>or --data custom.csv"] --> FE["ml/features.py<br/>40 aligned features (100% populated)"]
    FE --> SP["Stratified 70 / 15 / 15 Split<br/>Train 17,500 · Cal 3,750 · Test 3,750"]
    SP --> BM["Candidate Benchmark<br/>LR · RF · HistGB · XGBoost (5-fold CV)"]
    SP --> OP["Optuna TPE Search<br/>(--tune-trials N)"]
    OP --> XGB["XGBClassifier (early stopping)<br/>Trimmed to best_iteration + 1"]
    XGB --> CAL["Calibration Auto-Selection<br/>Raw vs Platt (additive) · Isotonic reported"]
    CAL --> SHAP["Native TreeSHAP (pred_contribs=True)<br/>Cross-checked vs shap.TreeExplainer (Δ=0.00)"]
    CAL --> CONF["Split-Conformal Quantiles (α=0.10)<br/>PD & Affordable-EMI 90% bands"]
    CAL --> FAIR["Fairness Audit (ml/fairness.py)<br/>DIR · TPR/FPR gaps"]
    FE --> DRIFT["Drift Baseline (ml/drift.py)<br/>10-bin histograms + 200 quantiles"]
    FE --> REG_EMI["XGBRegressor (31 leak-free features)<br/>Excludes loan_amnt & installment"]
    GER["UCI Statlog German Credit<br/>(1,000 rows · 5-fold CV)"] --> MET["artifacts/metrics.json"]
    XGB --> ART["artifacts/default_model.ubj<br/>(442 KB, pickle-free)"]
    REG_EMI --> ART2["artifacts/emi_model.ubj<br/>(656 KB, pickle-free)"]
    SHAP --> MET
    CONF --> MET
    FAIR --> MET
    DRIFT --> META["artifacts/model_metadata.json"]
```

### Exact TreeSHAP Calibration Invariant
Because Platt calibration is an affine transform of raw log-odds:
`logit_cal = a × logit_raw + b`

Scaling each TreeSHAP feature contribution by `a` and shifting the bias term by `a × base_raw + b` preserves **exact Shapley additivity** in calibrated log-odds space:
`base_cal + Σ(shap_cal_i) == logit_cal` (measured max additivity error `~10⁻⁶`; parity with `shap.TreeExplainer` = `0.00e+00`).

---

## 4. Underwriting Decision, Pricing & Recourse Flow

```mermaid
flowchart TD
    IN["Validated Application"] --> ML["ModelRegistry.score()<br/>Calibrated PD + 90% Band + TreeSHAP + ML EMI"]
    ML --> FOIR["Current-Income FOIR Policy<br/>safe_emi_cap = max(0, 0.50 × monthly_inc − existing_obligations)"]
    FOIR --> CHECK{"PD ≥ 60% or<br/>emi_considered ≤ 0?"}
    CHECK -->|Yes| REJ["Rejected<br/>recommended_loan = ₹ 0 (0%)<br/>Adverse Action Codes AA-01..AA-99"]
    CHECK -->|No| FULL{"Full loan repayable<br/>within career tenure?"}
    FULL -->|Yes & PD < 20% & FOIR ≤ 50%| APP["Approved"]
    FULL -->|Yes & PD < 40% & FOIR ≤ 60%| COND["Secured Approval (if collateral)<br/>else Approved with Conditions"]
    FULL -->|Yes (elevated risk/FOIR)| REV["Secured / Manual Review<br/>→ Officer Queue (pending_review)"]
    FULL -->|No| PART["≥50% & PD<40%: Partially Approved<br/>≥25%: Manual Review · <25%: Rejected"]
    APP & COND & REV & PART & REJ --> PRICE["Basel Expected Loss & Pricing<br/>EL = PD × LGD × EAD · Risk-Adjusted APR"]
    COND & REV & PART & REJ --> REC["Counterfactual Recourse (ml/recourse.py)<br/>Mutable features only (never history/income)"]
```

---

## 5. Security & Role-Based Access Control (RBAC)

- **Credentials & Secrets:** Loaded solely from `.env` or host environment variables via `_load_dotenv()` in `app.py` (never hardcoded). Passwords stored as salted `scrypt` hashes. API keys stored as SHA-256 hashes (shown only once on creation).
- **Auth Mechanisms:** Signed `HttpOnly`/`SameSite=Lax` session cookie (with HMAC CSRF token on state-changing forms), short-lived `PyJWT` (`POST /api/auth/token`), or `X-API-Key`.
- **Rate Limiting:** `Flask-Limiter` (`240/hr`, `60/min` default; configurable `RATELIMIT_STORAGE_URI`).
- **Headers & Output Safety:** `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, per-request nonce Content-Security-Policy (`script-src 'self' 'nonce-{nonce}'`), CSV formula-injection neutralization (`csv_safe_cell`), and parameterized SQLAlchemy queries.
- **Feature Flags:** Hidden admin/developer routes (`/api/docs`, `/api/openapi.json`, `/account/api-keys`, `/admin/models`) can be disabled completely (`404`) via `ENABLE_API_DOCS`, `ENABLE_API_KEYS`, and `ENABLE_MODEL_ADMIN`.

| Endpoint / Feature | Public | Applicant | Officer | Admin |
|---|:---:|:---:|:---:|:---:|
| `/login`, `/register`, `/api/health`, `/api/auth/token`, `/api/docs`, `/api/openapi.json` | ✓ | ✓ | ✓ | ✓ |
| `/`, `/fetch_pan`, `/parse-document`, `/predict`, `/model-insights`, `/compare`, `/account/password`, `/account/api-keys` | — | ✓ | ✓ | ✓ |
| `/history`, `/history/<id>`, `/history/<id>/report.pdf`, `/history/export.csv`, `/api/history` | — | Own only | All | All |
| `/api/predict`, `/api/customers/<pan>`, `/api/metrics`, `/api/drift` | — | ✓ | ✓ | ✓ |
| `/officer/queue`, `/officer/review/<id>`, `/batch`, `/batch/<id>/commit`, `/batch/<id>/download.csv`, `/portfolio`, `/api/portfolio`, `/customers` (create/edit/`<id>/applications`) | — | — | ✓ | ✓ |
| `/customers/<id>/delete`, `/admin/users`, `/admin/users/<id>/update`, `/admin/models`, `/admin/models/<v>/action` | — | — | — | ✓ |

---

## 6. Module Map

| Directory / File | Responsibility |
|---|---|
| `app.py` | Application factory, `.env` loader, security headers, rate limiter, Blueprint wiring, `flask seed-db` CLI |
| `routes/auth.py` | Login, self-registration (`applicant`), logout, password change (`/account/password`), admin user management (`/admin/users`), feature-flagged API key CRUD, JWT issuance |
| `routes/underwriting.py` | Loan form, PAN lookup, PDF parsing, scoring, history, PDF export, CSV export, scenario compare |
| `routes/customers.py` | Customer profile CRUD (with inline edit) & repeat-applications view (`/customers/<id>/applications`) |
| `routes/officer.py` | Manual review queue & immutable `ReviewEvent` transitions |
| `routes/batch.py` | DB-persisted bulk CSV underwriting (`BatchRun`, up to 500 rows), commit to History DB, downloadable scored CSV |
| `routes/insights.py` | Model Insights + drift monitor, Portfolio Analytics, feature-flagged Admin Model Registry & Shadow A/B |
| `routes/api.py` | JSON REST API + feature-flagged OpenAPI 3.1 spec & offline docs explorer |
| `ml/config.py` | Constants, bounds, feature lists, risk tiers, LGD/APR parameters, AA reason codes |
| `ml/features.py` | Strict validation (`math.isfinite`, bounds, PAN regex), shared engineering, INR formatting |
| `ml/finance.py` | EMI, loan size, amortization schedule, tenure cap, sensitivity matrix |
| `ml/pricing.py` | Basel Expected Loss (`PD × LGD × EAD`) & individualized APR breakdown |
| `ml/uncertainty.py` | Mondrian 5-bin split-conformal PD bands & conformal Affordable-EMI intervals |
| `ml/fairness.py` | Subgroup approval parity, TPR/FPR gaps, Disparate Impact Ratio |
| `ml/drift.py` | Pure-NumPy PSI & 2-sample KS drift detection against training baseline |
| `ml/recourse.py` | Mutable-only counterfactual recourse verified against model + policy |
| `ml/decision_engine.py` | Deterministic FOIR/tenure/risk-tier rules, `Rejected → ₹ 0` invariant, AA codes |
| `ml/explain.py` | Exact XGBoost native TreeSHAP + Platt log-odds additive scaling |
| `ml/db.py`, `ml/models.py` | SQLAlchemy setup, URI resolution, 8 ORM models (incl. `BatchRun`) & Alembic baseline `90a0346a68d6` |
| `ml/registry.py` | Thread-safe multi-version model loader & silent shadow scoring |
| `ml/security.py` | CSRF, RBAC decorators, JWT, API key hashing, audit logger, CSV sanitizer |
| `ml/logging_setup.py` | Structured JSON request logs with `X-Correlation-ID` |
| `services/` | `pdf_report.py` (ReportLab), `doc_parser.py` (`pypdf` + optional `pdf2image`/`pytesseract` OCR), `batch.py`, `analytics.py` |
| `train.py` | Offline pipeline: dataset gen or `--preset lendingclub` USD→INR loader, Optuna, CV benchmark, UCI German Credit, auto-cal, Mondrian conformal, fairness, drift baseline, SHAP parity check |
| `static/` & `templates/` | Responsive offline-first HTML/CSS/JS, dark mode, pure SVG charts, live What-If, EN/HI i18n |

---

## 7. Remaining Optional Notes & Future Work

All 15 previously identified gaps (CI env vars, Alembic baseline `90a0346a68d6`, `psycopg[binary]==3.3.11`, DB-persisted `BatchRun` + commit to History, `/account/password`, `/admin/users`, optional OCR hook, feature flags, responsive hamburger navbar + Account dropdown, strict `script-src` CSP nonces, Customer edit & repeat apps, expanded EN/HI i18n, Mondrian 5-bin conformal PD bands, LendingClub USD→INR loader adapter, and expanded `pytest` suite) are now resolved. Remaining optional items:
1. **Inline `style=` CSP attributes:** `script-src` is strictly nonce-protected (`'self' 'nonce-...'`); `style-src` retains `'unsafe-inline'` for template `style=` attributes.
2. **Scanned PDF OCR binaries:** `doc_parser.py` invokes `pdf2image` + `pytesseract` automatically when installed; OS binaries (`tesseract` and `poppler`) are not bundled in Python requirements.
3. **Large external datasets:** Users with Kaggle credentials can supply a LendingClub CSV via `python train.py --data <path> --preset lendingclub --fx-rate 83.5`.
4. **Browser E2E & WSGI server:** Playwright Chromium E2E tests are optional (not installed in `.venv`). Production self-hosting should run behind `gunicorn` / `waitress` instead of Flask's development server.
5. **High-risk Mondrian bin widths:** Low-risk bins are sharp (`±2.0–4.3 pp`), while high-risk binary residual bins (`PD ≥ 9.8%`) naturally stay wide (`±48.6–54.9 pp`) under distribution-free 90% coverage.
