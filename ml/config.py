"""Central configuration, domain constants, feature schemas, and labels."""

from pathlib import Path

APP_NAME = "CrediLens — In-Principle Loan Approval & XAI Risk System"
MODEL_VERSION = "3.0.0"

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODELS_REGISTRY_DIR = ARTIFACTS_DIR / "models"
DATA_DIR = BASE_DIR / "data"
BENCHMARKS_DIR = DATA_DIR / "benchmarks"
GERMAN_CREDIT_PATH = BENCHMARKS_DIR / "german.data"
CUSTOMERS_CSV_PATH = BASE_DIR / "customers.csv"
DEFAULT_HISTORY_DB_PATH = DATA_DIR / "loan_history.db"

DEFAULT_MODEL_PATH = ARTIFACTS_DIR / "default_model.ubj"
EMI_MODEL_PATH = ARTIFACTS_DIR / "emi_model.ubj"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

# Roles for RBAC
ROLE_APPLICANT = "applicant"
ROLE_OFFICER = "officer"
ROLE_ADMIN = "admin"
ALL_ROLES = (ROLE_APPLICANT, ROLE_OFFICER, ROLE_ADMIN)

# Credit economics & risk-based pricing (Basel-style EL = PD * LGD * EAD)
LGD_UNSECURED = 0.45
LGD_SECURED = 0.25
MIN_APR = 0.095
MAX_APR = 0.220
BASE_FUNDING_RATE = 0.082
OPEX_SPREAD = 0.015
COLLATERAL_APR_DISCOUNT = 0.012
LIQUIDITY_APR_DISCOUNT = 0.005

# Conformal uncertainty default significance level (0.10 => 90% coverage intervals)
CONFORMAL_ALPHA = 0.10

# Drift monitoring thresholds (Population Stability Index)
PSI_MODERATE_THRESHOLD = 0.10
PSI_HIGH_THRESHOLD = 0.25
DRIFT_MIN_SAMPLES = 20

# Standardized Adverse Action Reason Codes (mapped from top positive SHAP drivers)
ADVERSE_ACTION_CODES = {
    "foir_ratio": ("AA-01", "Total fixed monthly obligations too high relative to income"),
    "current_emi_ratio": ("AA-02", "Proposed monthly EMI exceeds prudent share of income"),
    "dti_ratio": ("AA-03", "Elevated pre-loan debt-to-income ratio"),
    "disposable_income": ("AA-04", "Insufficient residual disposable income after obligations"),
    "revol_util": ("AA-05", "High revolving credit utilization ratio"),
    "derogatory_score": ("AA-06", "Past delinquencies or derogatory public records on file"),
    "delinq_2yrs": ("AA-06", "Recent payment delinquency history within the past 2 years"),
    "pub_rec": ("AA-07", "Derogatory public credit record(s) present"),
    "savings_months": ("AA-08", "Insufficient liquid savings runway for emergencies"),
    "savings_to_loan": ("AA-08", "Low liquid savings relative to requested loan amount"),
    "savings": ("AA-08", "Limited liquid savings balance"),
    "loan_to_income": ("AA-09", "Requested loan amount high relative to annual income"),
    "total_debt_to_income": ("AA-10", "Combined debt exposure too high relative to annual income"),
    "existing_loan_burden": ("AA-11", "Significant remaining balance on existing active loan"),
    "existing_loan_emi": ("AA-11", "High existing loan monthly EMI commitment"),
    "loan_amnt": ("AA-12", "Requested loan amount increases repayment risk"),
    "emp_length": ("AA-13", "Limited employment tenure / stability history"),
    "collateral": ("AA-14", "Lack of qualifying collateral increases loss severity"),
    "emi_to_loan_ratio": ("AA-15", "Proposed EMI amortizes the principal too slowly"),
    "total_acc": ("AA-16", "Limited credit bureau depth / account history"),
}

# Lending policy constants (Indian retail lending benchmarks)
BASE_INTEREST_RATE = 0.115  # 11.5% p.a. baseline reducing-balance rate
RISK_TIER_RATES = {
    "Low": 0.105,
    "Medium": 0.125,
    "High": 0.150,
    "Very High": 0.180,
}

# Fixed Obligation to Income Ratio (FOIR): total monthly EMIs + fixed debt / monthly income
SAFE_FOIR_LIMIT = 0.50
CAUTION_FOIR_LIMIT = 0.60

# Conservative income projection (informational sensitivity only; never inflates Safe EMI)
CONSERVATIVE_ANNUAL_HIKE_RATE = 0.05
PROJECTION_HORIZON_YEARS = 5

# Career & tenure constraints
AVERAGE_CAREER_YEARS = 33
MIN_TENURE_MONTHS = 12
MAX_TENURE_MONTHS = 240  # 20-year retail loan ceiling

# Calibrated probability of default (PD) policy thresholds — single source of truth
RISK_LOW_MAX = 0.20  # PD < 20%  -> Low
RISK_MEDIUM_MAX = 0.40  # 20% <= PD < 40% -> Medium
RISK_REJECT_THRESHOLD = 0.60  # 40% <= PD < 60% -> High (review); PD >= 60% -> Very High (reject)

# Categorical vocabularies (exact order used in training and serving)
HOME_OWNERSHIP_CATEGORIES = ("RENT", "OWN", "MORTGAGE", "OTHER")
PURPOSE_CATEGORIES = (
    "debt_consolidation",
    "home_improvement",
    "education",
    "medical",
    "business",
    "personal",
    "vehicle",
    "other",
)

HOME_OWNERSHIP_LABELS = {
    "RENT": "Rented",
    "OWN": "Owned (Debt-free)",
    "MORTGAGE": "Mortgaged",
    "OTHER": "Other / Family-owned",
}

PURPOSE_LABELS = {
    "debt_consolidation": "Debt Consolidation",
    "home_improvement": "Home Improvement",
    "education": "Education",
    "medical": "Medical Expense",
    "business": "Business Expansion",
    "personal": "Personal Expense",
    "vehicle": "Vehicle Purchase",
    "other": "Other",
}

# Input bounds enforced consistently on both server validation and HTML forms
FIELD_BOUNDS = {
    "loan_amnt": (10_000.0, 10_000_000.0),
    "installment": (500.0, 500_000.0),
    "annual_inc": (100_000.0, 50_000_000.0),
    "monthly_debt": (0.0, 2_000_000.0),
    "emp_length": (0.0, float(AVERAGE_CAREER_YEARS)),
    "savings": (0.0, 50_000_000.0),
    "delinq_2yrs": (0.0, 20.0),
    "pub_rec": (0.0, 20.0),
    "revol_util": (0.0, 100.0),
    "total_acc": (1.0, 60.0),
    "existing_loan_amount": (0.0, 50_000_000.0),
    "existing_loan_remaining": (0.0, 50_000_000.0),
    "existing_loan_emi": (0.0, 2_000_000.0),
    "existing_loan_tenure": (0.0, 360.0),
}

# Primary classifier features (40 features — zero missing, zero hardcoded constants)
DEFAULT_MODEL_FEATURES = (
    # Raw numeric inputs (14)
    "loan_amnt",
    "installment",
    "annual_inc",
    "monthly_debt",
    "emp_length",
    "savings",
    "collateral",
    "delinq_2yrs",
    "pub_rec",
    "revol_util",
    "total_acc",
    "existing_loan_remaining",
    "existing_loan_emi",
    "existing_loan_tenure",
    # Categorical one-hot: home_ownership (4)
    *[f"home_ownership_{cat}" for cat in HOME_OWNERSHIP_CATEGORIES],
    # Categorical one-hot: purpose (8)
    *[f"purpose_{cat}" for cat in PURPOSE_CATEGORIES],
    # Engineered domain features (14)
    "monthly_income",
    "total_monthly_obligations",
    "dti_ratio",
    "current_emi_ratio",
    "foir_ratio",
    "loan_to_income",
    "total_debt_to_income",
    "savings_to_loan",
    "savings_months",
    "disposable_income",
    "derogatory_score",
    "has_existing_loan",
    "existing_loan_burden",
    "emi_to_loan_ratio",
)

# Secondary regressor features for predicting risk-adjusted affordable monthly EMI.
# Strictly excludes loan_amnt, installment, and any feature derived from them (zero leakage).
AFFORDABLE_EMI_FEATURES = (
    "annual_inc",
    "monthly_debt",
    "emp_length",
    "savings",
    "collateral",
    "delinq_2yrs",
    "pub_rec",
    "revol_util",
    "total_acc",
    "existing_loan_remaining",
    "existing_loan_emi",
    "existing_loan_tenure",
    *[f"home_ownership_{cat}" for cat in HOME_OWNERSHIP_CATEGORIES],
    *[f"purpose_{cat}" for cat in PURPOSE_CATEGORIES],
    "monthly_income",
    "total_monthly_obligations",
    "dti_ratio",
    "derogatory_score",
    "has_existing_loan",
    "existing_loan_burden",
    "remaining_work_years",
)

# Human-readable labels for SHAP visualizations and narratives
FEATURE_LABELS = {
    "loan_amnt": "Requested Loan Amount",
    "installment": "Proposed Monthly EMI",
    "annual_inc": "Annual Income",
    "monthly_debt": "Other Monthly Obligations",
    "emp_length": "Employment Experience",
    "savings": "Liquid Savings",
    "collateral": "Collateral Available",
    "delinq_2yrs": "Past Delinquencies (2 yrs)",
    "pub_rec": "Derogatory Public Records",
    "revol_util": "Credit Utilization (%)",
    "total_acc": "Total Credit Accounts",
    "existing_loan_remaining": "Existing Loan Balance",
    "existing_loan_emi": "Existing Loan EMI",
    "existing_loan_tenure": "Existing Loan Tenure Left",
    "home_ownership_RENT": "Home Status: Rented",
    "home_ownership_OWN": "Home Status: Owned",
    "home_ownership_MORTGAGE": "Home Status: Mortgaged",
    "home_ownership_OTHER": "Home Status: Other",
    "purpose_debt_consolidation": "Purpose: Debt Consolidation",
    "purpose_home_improvement": "Purpose: Home Improvement",
    "purpose_education": "Purpose: Education",
    "purpose_medical": "Purpose: Medical",
    "purpose_business": "Purpose: Business",
    "purpose_personal": "Purpose: Personal",
    "purpose_vehicle": "Purpose: Vehicle",
    "purpose_other": "Purpose: Other",
    "monthly_income": "Monthly Income",
    "total_monthly_obligations": "Existing Total Monthly Debt",
    "dti_ratio": "Pre-Loan Debt-to-Income Ratio",
    "current_emi_ratio": "Proposed EMI / Income Ratio",
    "foir_ratio": "Total FOIR (All Obligations / Income)",
    "loan_to_income": "Loan-to-Annual-Income Ratio",
    "total_debt_to_income": "Total Exposure / Annual Income",
    "savings_to_loan": "Savings Coverage vs Loan",
    "savings_months": "Emergency Savings Runway (Months)",
    "disposable_income": "Post-EMI Disposable Income",
    "derogatory_score": "Credit Derogatory Score",
    "has_existing_loan": "Has Existing Loan",
    "existing_loan_burden": "Existing Balance / Annual Income",
    "emi_to_loan_ratio": "Annualized EMI / Loan Pace",
    "remaining_work_years": "Remaining Working Years",
}

# Features where a positive SHAP value represents a higher default risk
RISK_TIERS = (
    ("Low", 0.0, RISK_LOW_MAX),
    ("Medium", RISK_LOW_MAX, RISK_MEDIUM_MAX),
    ("High", RISK_MEDIUM_MAX, RISK_REJECT_THRESHOLD),
    ("Very High", RISK_REJECT_THRESHOLD, 1.01),
)
