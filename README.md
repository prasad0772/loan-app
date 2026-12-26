# CrediLens — Explainable AI Credit Underwriting Platform

An end-to-end **Flask + XGBoost + Exact TreeSHAP** loan approval and risk-intelligence platform built as an M.Tech Final Year Project. It combines Optuna-tuned calibrated default-risk modeling, a real public benchmark (**UCI Statlog German Credit**), conformal uncertainty intervals, Basel Expected Loss pricing, actionable counterfactual recourse, fairness & drift auditing, role-based underwriting workflows, bulk CSV scoring, ReportLab PDF letters, salary-slip PDF parsing, and a bilingual English/Hindi offline-first UI with dark mode.

For detailed system diagrams, database schema, security matrix, and ML pipeline internals, see **[ARCHITECTURE.md](ARCHITECTURE.md)**.

> **Data Transparency:** Primary INR underwriting models train on a documented, reproducible INR-calibrated synthetic dataset (`N = 25,000`, `seed = 42`, `17.38%` default rate, nonlinear credit-stress interactions) because no real Indian bank CSV was included in the repo. Real-world generalization is separately benchmarked on **UCI Statlog German Credit** (`1,000` rows). Any custom INR-scaled CSV can be used via `python train.py --data path/to/file.csv`.

---

## Quick Overview of Features

- **ML & XAI:** 40 aligned features (zero train–serve skew), Optuna tuning, auto-selected calibration (Raw/Platt), exact native TreeSHAP (`0.00e+00` diff vs. `shap.TreeExplainer`), Global SHAP importance + Top-6 dependence scatter plots, leak-free Affordable-EMI regressor (`R² = 0.9867`), and UCI German Credit 5-fold CV benchmark.
- **Risk Economics & Responsible AI:** Basel Expected Loss (`EL = PD × LGD × EAD`), individualized Risk-Based APR decomposition, **Mondrian 5-bin split-conformal 90% PD bands** (`28.73%` mean width; `±2.0–4.3 pp` for low-risk borrowers) + conformal EMI bands, Fairness subgroup audit (Disparate Impact Ratio, TPR/FPR gaps), and live PSI/KS drift monitoring.
- **Decision Intelligence:** Actionable Counterfactual Recourse (*"Path to Approval"* over mutable features only), live debounced ML What-If re-scoring sliders (`save_history: false`), and side-by-side scenario/applicant comparison (`/compare`).
- **Banking Workflows:** Auth & RBAC (`Applicant`, `Officer`, `Admin`), `scrypt` password hashing, in-app password change (`/account/password`), Admin user management (`/admin/users`), CSRF protection, strict CSP nonces (`script-src 'self' 'nonce-...'`), Credit Officer Manual Review Queue with immutable `ReviewEvent` timeline, SQLAlchemy ORM + Alembic migration `90a0346a68d6` (SQLite locally / PostgreSQL via `DATABASE_URL` + `psycopg[binary]==3.3.11`), Customer Directory CRUD with inline edit & repeat-applications view (`/customers/<id>/applications`), **DB-persisted Bulk CSV scoring** (`BatchRun`, up to 500 rows, commit to History DB), ReportLab PDF sanction / adverse-action letters (`AA-01`..`AA-99`), salary-slip PDF parsing (`pypdf` + optional `pdf2image`/`pytesseract` OCR hook), and Portfolio Analytics dashboard.
- **UX & Quality:** Responsive hamburger navbar + Account dropdown, offline-first UI (zero external CDNs), Dark Mode, expanded English / Hindi (`EN | हिं`) toggle, `₹1L`–`₹50L` presets, localStorage form drafts, toast notifications, keyboard shortcuts (`?`, `d`, `g+e/h/m/p/q/b`), structured JSON logging with `X-Correlation-ID`, and GitHub Actions CI (`ruff`, `bandit`, Alembic empty-DB upgrade check, `pytest`).

---

## Step-by-Step Download & Local Setup

### 1. Prerequisites
- **Python 3.11+** (`python --version`)
- **Git** (`git --version`)
- *(Optional)* **Node.js 18+** only if regenerating the Floorplan diagram
- *(Optional)* **Tesseract OCR** only if extending `doc_parser.py` for scanned image PDFs

### 2. Download (Clone) the Repository

```bash
git clone https://github.com/prasad0772/loan-app.git
cd loan-app
```

*(Alternatively, download the ZIP from GitHub → extract → open a terminal inside the extracted folder.)*

### 3. Create a Virtual Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

**macOS / Linux (Bash):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

*(For lean production/runtime-only servers without training, testing, or linting tools, run `pip install -r requirements.txt` instead.)*

### 4. Create `.env` and Set Your Secret Key & Passwords

All credentials live strictly in `.env` (never hardcoded in source code and ignored by Git via `.gitignore`).

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux (Bash):**
```bash
cp .env.example .env
```

Generate a fresh cryptographically random `SECRET_KEY`:
```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Open `.env` in your editor and replace the placeholders with your own values:

```env
SECRET_KEY=<paste-the-64-char-hex-string-from-above>
FLASK_DEBUG=0
PORT=5000

# Leave blank to use local SQLite (data/loan_history.db).
# For PostgreSQL in production, set e.g. postgresql://user:pass@host:5432/dbname
DATABASE_URL=

# Use memory:// locally; set redis://host:6379/0 for multi-instance production
RATELIMIT_STORAGE_URI=memory://

# Feature flags for hidden/admin endpoints (set to 0 to return 404)
ENABLE_API_DOCS=1
ENABLE_API_KEYS=1
ENABLE_MODEL_ADMIN=1

# Initial accounts seeded into the database (use strong unique passwords!)
CREDILENS_ADMIN_EMAIL=admin@yourdomain.local
CREDILENS_ADMIN_PASS=<your-strong-admin-password>

CREDILENS_OFFICER_EMAIL=officer@yourdomain.local
CREDILENS_OFFICER_PASS=<your-strong-officer-password>

CREDILENS_APPLICANT_EMAIL=applicant@yourdomain.local
CREDILENS_APPLICANT_PASS=<your-strong-applicant-password>
```

> **How account seeding & password updates work:**
> - On first startup (or when you run `flask --app app:app seed-db`), CrediLens creates each account whose email **and** password are set in `.env` (skipping any blank entry).
> - Seeding is **idempotent**: changing a password in `.env` later will **not** automatically overwrite an existing user already stored in `data/loan_history.db`.
> - To reset an existing local user's password:
>   - Logged-in users can change their password directly at **`/account/password`** (Account dropdown → *Change Password*),
>   - Admins can manage user roles and active status at **`/admin/users`** (Account dropdown → *Users*),
>   - Or delete `data/loan_history.db` (if you don't need saved local history) and restart the app, **or** update directly via Python:
>     ```bash
>     python -c "import os; from app import app; from ml.db import db; from ml.models import User; ctx=app.app_context(); ctx.push(); u=User.query.filter_by(email=os.environ['CREDILENS_ADMIN_EMAIL']).first(); u.set_password(os.environ['CREDILENS_ADMIN_PASS']); db.session.commit(); print('Password updated for', u.email)"
>     ```
> - New applicants can also register directly at **`/register`** (self-registration always receives the least-privilege `applicant` role).

### 5. Apply Migrations, Seed Database & Launch the Server

```bash
# Optional: create tables via Alembic baseline revision (recommended for PostgreSQL / fresh DBs)
# PowerShell: $env:AUTO_CREATE_TABLES="0"; $env:AUTO_SEED="0"; flask --app app:app db upgrade
# Bash:       AUTO_CREATE_TABLES=0 AUTO_SEED=0 flask --app app:app db upgrade

flask --app app:app seed-db
python app.py
```

Open **`http://127.0.0.1:5000`** in your browser and sign in using the email and password you configured in `.env`.

*(Set `FLASK_DEBUG=1` in `.env` only during local development; keep `FLASK_DEBUG=0` in production.)*

---

## Navigation & Direct Backend Endpoints

**Shown in the UI navigation bar:**
- **Evaluate** (`/`) — PAN quick-lookup, demo chips, digital salary-slip PDF autofill, loan form with live EMI/FOIR preview
- **Model Insights** (`/model-insights`) — Primary & UCI German Credit benchmarks, ROC/PR/Calibration curves, Global SHAP & Dependence plots, Fairness audit, live PSI/KS drift monitor
- **History** (`/history`) — Filterable audit log, CSV export, PDF report download, scenario comparison
- **Officer / Admin views:** **Review Queue** (`/officer/queue`), **Batch CSV** (`/batch`), **Portfolio** (`/portfolio`), **Customers** (`/customers`)

**Direct routes hidden from the UI navbar (feature-flagged via `ENABLE_MODEL_ADMIN`, `ENABLE_API_KEYS`, `ENABLE_API_DOCS`):**
- `/admin/models` — Model Registry & Shadow A/B disagreement view *(Admin only)*
- `/account/api-keys` — Create / revoke hashed `X-API-Key` credentials *(Login required)*
- `/api/docs` & `/api/openapi.json` — OpenAPI 3.1 spec & endpoint explorer
- `/api/health` — Public health check
- `POST /api/auth/token` — Obtain short-lived JWT (`Authorization: Bearer <token>`)
- `POST /api/predict` — Score JSON payload (`save_history: false` for live What-If)
- `GET /api/customers/<pan>`, `/api/metrics`, `/api/drift`, `/api/portfolio`, `/api/history`

---

## Common Commands

```bash
# Retrain v3.0 models with Optuna hyperparameter search & regenerate all metrics/artifacts
python train.py --tune-trials 15 --version 3.0.0

# Train on your own INR-scaled CSV matching the application schema
python train.py --data path/to/loans.csv

# Train directly on a downloaded LendingClub CSV (USD -> INR conversion adapter)
python train.py --data path/to/accepted_2007_to_2018Q4.csv --preset lendingclub --fx-rate 83.5

# Generate 2 synthetic sample salary-slip PDFs for demoing PDF autofill
python scripts/make_sample_slip.py

# Run test suite, linter, formatter check, and security scanner
pytest -v
ruff check .
ruff format --check .
bandit -c pyproject.toml -r app.py train.py ml routes services

# Refresh local AST knowledge graph (outputs to graphify-out/)
graphify update .

# One-time cleanup if legacy cached bytecode is still tracked in Git
git rm --cached __pycache__/app.cpython-311.pyc
```

---

## Verified Benchmark Results (`v3.0.0`)

### Primary Benchmark — INR-Calibrated Dataset (`N = 25,000`, `70/15/15` split, `PD ≥ 40%` cutoff)

| Model | 5-Fold CV AUC | Test ROC-AUC | PR-AUC | Brier | Log-Loss | ECE | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8640 ± 0.0018 | 0.8582 | 0.6565 | 0.0947 | 0.3150 | 0.0152 | 0.5676 |
| Random Forest | 0.8567 ± 0.0024 | 0.8553 | 0.6478 | 0.0958 | 0.3194 | 0.0158 | 0.5761 |
| HistGradientBoosting | 0.8644 ± 0.0027 | 0.8552 | 0.6574 | 0.0944 | 0.3161 | 0.0125 | 0.5785 |
| XGBoost (Raw) | 0.8679 ± 0.0031 | 0.8607 | 0.6657 | 0.0930 | 0.3112 | 0.0130 | 0.5883 |
| **XGBoost + Platt (Active)** | **0.8679 ± 0.0031** | **0.8607** | **0.6657** | **0.0931** | **0.3114** | **0.0134** | **0.5897** |

### Real Public Benchmark — UCI Statlog German Credit (`1,000` rows, `61` features, 5-fold CV)

| Model | CV ROC-AUC | CV Brier | CV F1 @ 40% |
|---|---:|---:|---:|
| Logistic Regression | 0.7813 ± 0.0207 | 0.1687 | 0.5743 |
| Random Forest | 0.7867 ± 0.0212 | 0.1679 | 0.5818 |
| HistGradientBoosting | 0.7746 ± 0.0277 | 0.1669 | 0.5836 |
| **XGBoost** | **0.7909 ± 0.0192** | **0.1621** | **0.5973** |

- **SHAP Parity:** `max |native TreeSHAP - shap.TreeExplainer| = 0.00e+00` (`200 × 40` entries)
- **Mondrian 5-Bin Conformal PD Bands (90% target):** `mean width = 28.73%` (down from `35.38%` global split-conformal); low-risk bins: `±2.02 pp` (`[0, 2.13%]`), `±4.27 pp` (`[2.13, 4.45%]`), `±9.44 pp` (`[4.45, 9.80%]`)
- **Conformal EMI Regressor (31 leak-free features):** `R² = 0.9867`, `MAE = ₹ 1,228`, `q₉₀ = ±₹ 2,703`, **89.0% empirical test coverage**
- **Fairness (4/5ths rule `0.80–1.25`):** `home_ownership` DIR `0.965` · `experience_band` DIR `0.899` · `purpose` DIR `0.877` (all **PASS**)
- **Quality Gates (verified locally):** `ruff` **0 errors** · `bandit` **0 issues across 5,288 LOC** · `pytest` **16/16 passing** (p95 scoring + TreeSHAP `< 150ms`) · Alembic `90a0346a68d6` empty-DB upgrade verified

---

## Deployment Notes (Vercel / Cloud)

- Modern zero-config Flask detection via [vercel.json](vercel.json) and lean [requirements.txt](requirements.txt) (dev/ML training packages stay in `requirements-dev.txt`).
- Configure **all** variables from `.env.example` in your hosting platform's Environment Variables dashboard (especially `SECRET_KEY`, `DATABASE_URL`, and `CREDILENS_*_{EMAIL,PASS}`).
- Note: Serverless instances fall back to ephemeral `/tmp` SQLite if `DATABASE_URL` is blank. PostgreSQL support is pre-installed via `psycopg[binary]==3.3.11` in [requirements.txt](requirements.txt).
- `.env` is excluded by both `.gitignore` and `.vercelignore`.
