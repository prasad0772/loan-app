"""CrediLens v3.0 reproducible training, Optuna tuning, auto-calibration, real-benchmark,
conformal uncertainty, fairness auditing, drift baseline, and SHAP verification pipeline.

Usage:
    python train.py                        # Full v3.0 training + German Credit benchmark
    python train.py --tune-trials 15       # Run Optuna hyperparameter optimization first
    python train.py --data my_loans.csv    # Train from a custom INR-scaled CSV
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import shap
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.config import (
    AFFORDABLE_EMI_FEATURES,
    ARTIFACTS_DIR,
    BASE_INTEREST_RATE,
    CONFORMAL_ALPHA,
    DATA_DIR,
    DEFAULT_MODEL_FEATURES,
    DEFAULT_MODEL_PATH,
    EMI_MODEL_PATH,
    FEATURE_LABELS,
    GERMAN_CREDIT_PATH,
    HOME_OWNERSHIP_CATEGORIES,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_VERSION,
    MODELS_REGISTRY_DIR,
    PURPOSE_CATEGORIES,
    RISK_LOW_MAX,
    RISK_MEDIUM_MAX,
    RISK_REJECT_THRESHOLD,
    SAFE_FOIR_LIMIT,
)
from ml.drift import build_reference_baseline
from ml.fairness import run_fairness_audit
from ml.features import engineer_features_dataframe
from ml.finance import calculate_max_allowed_tenure, calculate_required_emi
from ml.uncertainty import (
    compute_conformal_emi_quantile,
    compute_conformal_pd_interval,
    compute_conformal_pd_quantile,
    compute_mondrian_pd_bins,
    evaluate_conformal_coverage,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_indian_credit_dataset(n_samples: int = 25_000, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic INR-calibrated synthetic retail credit dataset with nonlinear interactions."""
    rng = np.random.default_rng(seed)
    emp_length = np.clip(rng.gamma(shape=2.3, scale=3.2, size=n_samples), 0.0, 32.0).round(1)
    income_log = rng.normal(loc=13.38, scale=0.62, size=n_samples) + 0.03 * np.minimum(emp_length, 15.0)
    annual_inc = np.clip(np.exp(income_log), 180_000.0, 8_000_000.0).round(-2)
    monthly_inc = annual_inc / 12.0

    home_ownership = rng.choice(HOME_OWNERSHIP_CATEGORIES, size=n_samples, p=[0.42, 0.24, 0.26, 0.08])
    purpose = rng.choice(PURPOSE_CATEGORIES, size=n_samples, p=[0.20, 0.16, 0.10, 0.07, 0.10, 0.18, 0.14, 0.05])
    total_acc = np.clip(rng.poisson(lam=3.5 + 0.45 * emp_length + 0.35 * (income_log - 12.5)), 1, 45).astype(float)
    revol_util = np.clip(rng.beta(a=2.2, b=3.6, size=n_samples) * 95.0 + 3.0, 2.0, 99.0).round(1)

    has_existing_loan = (rng.random(n_samples) < 0.46).astype(int)
    existing_loan_amount = np.where(
        has_existing_loan == 1,
        np.clip(annual_inc * rng.uniform(0.35, 2.4, size=n_samples), 50_000.0, 10_000_000.0),
        0.0,
    ).round(-2)
    existing_loan_remaining = np.where(
        has_existing_loan == 1,
        (existing_loan_amount * rng.uniform(0.15, 0.92, size=n_samples)).round(-2),
        0.0,
    )
    existing_loan_tenure = np.where(has_existing_loan == 1, rng.integers(6, 181, size=n_samples).astype(float), 0.0)
    existing_loan_emi = np.where(
        has_existing_loan == 1,
        np.array(
            [
                calculate_required_emi(rem, BASE_INTEREST_RATE, int(max(ten, 6))) if flag == 1 else 0.0
                for rem, ten, flag in zip(existing_loan_remaining, existing_loan_tenure, has_existing_loan, strict=True)
            ]
        ),
        0.0,
    )
    existing_loan_emi = np.minimum(existing_loan_emi, monthly_inc * 0.55).round(0)

    debt_frac = np.clip(rng.beta(a=1.8, b=9.0, size=n_samples), 0.0, 0.42)
    monthly_debt = np.maximum(0.0, np.minimum(monthly_inc * debt_frac, monthly_inc - existing_loan_emi - 2000.0)).round(
        -1
    )

    dti_existing = (monthly_debt + existing_loan_emi) / np.maximum(monthly_inc, 1.0)
    stress_factor = np.clip((revol_util / 100.0) * 0.9 + dti_existing * 1.4 - 0.35, 0.05, 2.5)
    delinq_2yrs = np.clip(rng.poisson(lam=0.22 * (stress_factor**1.4)), 0, 8).astype(float)
    pub_rec = np.clip(rng.poisson(lam=0.09 * (stress_factor**1.6)), 0, 5).astype(float)

    savings_months_latent = rng.lognormal(
        mean=1.45 - 0.55 * dti_existing + 0.04 * np.minimum(emp_length, 15.0), sigma=0.78
    )
    savings = np.clip(savings_months_latent * (monthly_inc * 0.45), 0.0, 25_000_000.0).round(-2)

    collateral_prob = (
        0.22
        + 0.38 * (purpose == "vehicle")
        + 0.25 * (purpose == "home_improvement")
        + 0.22 * (purpose == "business")
        + 0.14 * (home_ownership == "OWN")
        - 0.10 * (purpose == "personal")
    )
    collateral = (rng.random(n_samples) < np.clip(collateral_prob, 0.08, 0.85)).astype(int)

    purpose_mult = np.select(
        [
            purpose == "home_improvement",
            purpose == "business",
            purpose == "vehicle",
            purpose == "education",
            purpose == "debt_consolidation",
        ],
        [1.15, 1.25, 0.85, 0.95, 0.90],
        default=0.65,
    )
    loan_amnt = np.clip(
        annual_inc * rng.lognormal(mean=-0.35, sigma=0.55, size=n_samples) * purpose_mult,
        25_000.0,
        7_500_000.0,
    ).round(-3)

    chosen_tenure = rng.choice(
        [24, 36, 48, 60, 84, 120, 156, 180],
        size=n_samples,
        p=[0.06, 0.14, 0.16, 0.22, 0.16, 0.13, 0.07, 0.06],
    )
    max_tenures = np.array([calculate_max_allowed_tenure(e) for e in emp_length])
    effective_tenure = np.minimum(chosen_tenure, np.maximum(max_tenures, 12))
    base_emi = np.array(
        [
            calculate_required_emi(amt, BASE_INTEREST_RATE, int(ten))
            for amt, ten in zip(loan_amnt, effective_tenure, strict=True)
        ]
    )
    installment = np.clip(base_emi * rng.uniform(0.70, 1.25, size=n_samples), 1000.0, 400_000.0).round(0)

    raw = pd.DataFrame(
        {
            "loan_amnt": loan_amnt,
            "installment": installment,
            "annual_inc": annual_inc,
            "monthly_debt": monthly_debt,
            "emp_length": emp_length,
            "savings": savings,
            "collateral": collateral,
            "delinq_2yrs": delinq_2yrs,
            "pub_rec": pub_rec,
            "revol_util": revol_util,
            "total_acc": total_acc,
            "home_ownership": home_ownership,
            "purpose": purpose,
            "has_existing_loan": has_existing_loan,
            "existing_loan_amount": existing_loan_amount,
            "existing_loan_remaining": existing_loan_remaining,
            "existing_loan_emi": existing_loan_emi,
            "existing_loan_tenure": existing_loan_tenure,
        }
    )
    eng = engineer_features_dataframe(raw)

    purpose_risk = np.select(
        [
            purpose == "business",
            purpose == "debt_consolidation",
            purpose == "medical",
            purpose == "personal",
            purpose == "vehicle",
            purpose == "home_improvement",
            purpose == "education",
        ],
        [0.48, 0.36, 0.28, 0.16, -0.22, -0.28, -0.10],
        default=0.10,
    )
    home_risk = np.select(
        [home_ownership == "OWN", home_ownership == "MORTGAGE", home_ownership == "RENT"],
        [-0.36, -0.14, 0.24],
        default=0.05,
    )

    foir = eng["foir_ratio"].values
    dti = eng["dti_ratio"].values
    lti = eng["loan_to_income"].values
    sav_mo = eng["savings_months"].values
    derog = eng["derogatory_score"].values
    util_norm = eng["revol_util"].values / 100.0
    under_interest = (eng["emi_to_loan_ratio"].values < BASE_INTEREST_RATE + 0.02).astype(float)

    # Realistic nonlinear credit-stress interactions (regime shifts & compound risk)
    cliff_foir_util = 1.65 * ((foir > 0.50) & (util_norm > 0.60)).astype(float)
    thin_buffer_derog = 1.15 * ((sav_mo < 2.0) & (derog > 0)).astype(float)
    secured_business_mitig = -0.62 * ((purpose == "business") & (collateral == 1)).astype(float)
    early_career_high_lti = 0.78 * ((emp_length < 2.5) & (lti > 1.1)).astype(float)
    prime_borrower_bonus = -0.85 * ((foir < 0.38) & (sav_mo > 6.0) & (derog == 0)).astype(float)

    latent_logit = (
        -2.75
        + 2.45 * np.maximum(0.0, foir - 0.30)
        + 2.20 * (np.maximum(0.0, foir - 0.52) ** 1.45)
        + 1.15 * dti
        + 0.65 * np.maximum(0.0, lti - 0.65)
        + 1.25 * util_norm
        + 0.75 * np.maximum(0.0, util_norm - 0.65)
        + 0.48 * derog
        + cliff_foir_util
        + thin_buffer_derog
        + secured_business_mitig
        + early_career_high_lti
        + prime_borrower_bonus
        - 0.14 * np.log1p(sav_mo) * 2.0
        + 0.42 * (sav_mo < 1.5).astype(float)
        - 0.45 * collateral
        - 0.04 * np.minimum(emp_length, 16.0)
        + 0.45 * under_interest
        + 0.25 * eng["existing_loan_burden"].values
        - 0.025 * np.minimum(total_acc, 18.0)
        + purpose_risk
        + home_risk
        + rng.normal(0.0, 0.38, size=n_samples)
    )

    true_pd = _sigmoid(latent_logit)
    raw["default"] = (rng.random(n_samples) < true_pd).astype(int)

    # Leak-free target for affordable monthly EMI regressor
    base_foir_cap = np.maximum(0.0, SAFE_FOIR_LIMIT * monthly_inc - (monthly_debt + existing_loan_emi))
    risk_haircut = np.clip(
        1.0
        - 0.08 * np.minimum(delinq_2yrs, 4.0)
        - 0.10 * np.minimum(pub_rec, 3.0)
        - 0.22 * np.maximum(0.0, util_norm - 0.55)
        + 0.06 * collateral
        + 0.04 * (home_ownership == "OWN").astype(float)
        + 0.03 * np.minimum(savings / np.maximum(monthly_inc * 3.0, 1.0), 2.0)
        - 0.08 * (emp_length < 1.5).astype(float),
        0.35,
        1.12,
    )
    raw["affordable_emi"] = np.maximum(
        500.0, base_foir_cap * risk_haircut * rng.lognormal(0.0, 0.06, size=n_samples)
    ).round(0)
    return raw


def benchmark_german_credit(path: Path = GERMAN_CREDIT_PATH, seed: int = 42) -> dict[str, Any] | None:
    """Run real-world 5-fold stratified CV benchmark on UCI Statlog German Credit (1,000 rows)."""
    if not path.exists():
        return None
    cols = [
        "checking_status",
        "duration",
        "credit_history",
        "purpose",
        "credit_amount",
        "savings_status",
        "employment",
        "installment_commitment",
        "personal_status",
        "other_parties",
        "residence_since",
        "property_magnitude",
        "age",
        "other_payment_plans",
        "housing",
        "existing_credits",
        "job",
        "num_dependents",
        "own_telephone",
        "foreign_worker",
        "class",
    ]
    df = pd.read_csv(path, sep=r"\s+", header=None, names=cols)
    y = (df["class"].astype(int) == 2).astype(int).values  # 2 = bad credit (default)
    X_raw = df.drop(columns=["class"])
    X = pd.get_dummies(X_raw, drop_first=False, dtype=float)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    models = {
        "Logistic Regression": lambda: Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=0.5))]
        ),
        "Random Forest": lambda: RandomForestClassifier(n_estimators=200, max_depth=8, random_state=seed, n_jobs=-1),
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(
            max_iter=150, max_depth=4, learning_rate=0.05, random_state=seed
        ),
        "XGBoost": lambda: xgb.XGBClassifier(
            n_estimators=180,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
        ),
    }
    results = []
    for name, factory in models.items():
        aucs, briers, f1s = [], [], []
        for tr, va in cv.split(X, y):
            m = factory()
            m.fit(X.iloc[tr], y[tr])
            probs = m.predict_proba(X.iloc[va])[:, 1]
            aucs.append(roc_auc_score(y[va], probs))
            briers.append(brier_score_loss(y[va], probs))
            f1s.append(f1_score(y[va], (probs >= 0.40).astype(int), zero_division=0))
        results.append(
            {
                "model": name,
                "cv_roc_auc_mean": round(float(np.mean(aucs)), 4),
                "cv_roc_auc_std": round(float(np.std(aucs)), 4),
                "cv_brier": round(float(np.mean(briers)), 4),
                "cv_f1_at_40": round(float(np.mean(f1s)), 4),
            }
        )
    return {
        "dataset": "UCI Statlog German Credit (Real Public Benchmark)",
        "citation": "Hofmann, H. (1994), UCI Machine Learning Repository",
        "rows": int(len(df)),
        "features_after_encoding": int(X.shape[1]),
        "default_rate_pct": round(float(y.mean() * 100.0), 1),
        "cv_folds": 5,
        "results": results,
    }


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def _calibration_curve_points(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    pts: list[dict[str, float]] = []
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if mask.sum() >= 10:
            pts.append(
                {
                    "bin_mid": round(float((lo + hi) / 2.0), 3),
                    "mean_pred": round(float(y_prob[mask].mean()), 4),
                    "frac_pos": round(float(y_true[mask].mean()), 4),
                    "count": int(mask.sum()),
                }
            )
    return pts


def _downsample_curve(xs: np.ndarray, ys: np.ndarray, max_points: int = 60) -> list[dict[str, float]]:
    idxs = (
        np.arange(len(xs)) if len(xs) <= max_points else np.unique(np.linspace(0, len(xs) - 1, max_points, dtype=int))
    )
    return [{"x": round(float(xs[i]), 4), "y": round(float(ys[i]), 4)} for i in idxs]


def _eval_classifier_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.40) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6))), 4),
        "ece": round(_compute_ece(y_true, y_prob), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def _fit_platt_scaler(raw_logits: np.ndarray, y_val: np.ndarray) -> tuple[float, float]:
    lr = LogisticRegression(C=10.0, solver="lbfgs")
    lr.fit(raw_logits.reshape(-1, 1), y_val)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def _tune_xgboost(X_train: pd.DataFrame, y_train: np.ndarray, trials: int, seed: int) -> dict[str, Any]:
    print(f"Running Optuna hyperparameter search ({trials} trials, 3-fold CV) ...")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 220, 520),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
            "subsample": trial.suggest_float("subsample", 0.72, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 0.95),
            "min_child_weight": trial.suggest_int("min_child_weight", 5, 25),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 3.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.8, 6.0, log=True),
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "random_state": seed,
            "n_jobs": -1,
        }
        losses = []
        for tr, va in cv.split(X_train, y_train):
            m = xgb.XGBClassifier(**params)
            m.fit(X_train.iloc[tr], y_train[tr], verbose=False)
            probs = m.predict_proba(X_train.iloc[va])[:, 1]
            losses.append(log_loss(y_train[va], np.clip(probs, 1e-6, 1 - 1e-6)))
        return float(np.mean(losses))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    best = study.best_params
    print(f"  Optuna best log-loss={study.best_value:.4f} | params={best}")
    return {
        **best,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "random_state": seed,
        "n_jobs": -1,
    }


def load_lendingclub_csv(path: Path, fx_rate: float = 83.5, max_rows: int = 40_000) -> pd.DataFrame:
    """Adapt a LendingClub-schema USD CSV into the CrediLens INR feature schema."""
    raw = pd.read_csv(path, low_memory=False, nrows=max_rows)
    bad_statuses = {
        "Charged Off",
        "Default",
        "Late (31-120 days)",
        "Does not meet the credit policy. Status:Charged Off",
    }
    default_col = raw["loan_status"].astype(str).isin(bad_statuses).astype(int)
    purpose_map = {
        "debt_consolidation": "debt_consolidation",
        "credit_card": "debt_consolidation",
        "home_improvement": "home_improvement",
        "educational": "education",
        "medical": "medical",
        "small_business": "business",
        "car": "vehicle",
    }
    home_map = {"OWN": "OWN", "MORTGAGE": "MORTGAGE", "RENT": "RENT"}
    emp = (
        raw.get("emp_length", pd.Series(["5 years"] * len(raw)))
        .astype(str)
        .str.extract(r"(\d+)")[0]
        .astype(float)
        .fillna(5.0)
        .clip(0, 33)
    )
    annual_inc = (raw["annual_inc"].astype(float).fillna(50_000) * fx_rate).clip(100_000, 50_000_000)
    loan_amnt = (raw["loan_amnt"].astype(float).fillna(10_000) * fx_rate).clip(10_000, 10_000_000)
    installment = (raw["installment"].astype(float).fillna(300) * fx_rate).clip(500, 500_000)
    dti = raw.get("dti", pd.Series([15.0] * len(raw))).astype(float).fillna(15.0).clip(0, 60)
    monthly_debt = np.minimum((annual_inc / 12.0) * (dti / 100.0), annual_inc / 12.0)
    revol_util = raw.get("revol_util", pd.Series([35.0] * len(raw))).astype(str).str.rstrip("%")
    revol_util = pd.to_numeric(revol_util, errors="coerce").fillna(35.0).clip(0, 100)
    out = pd.DataFrame(
        {
            "loan_amnt": loan_amnt,
            "installment": installment,
            "annual_inc": annual_inc,
            "monthly_debt": monthly_debt,
            "emp_length": emp,
            "savings": (annual_inc * 0.25).clip(0, 25_000_000),
            "collateral": (raw["home_ownership"].astype(str).str.upper() == "MORTGAGE").astype(int),
            "delinq_2yrs": raw.get("delinq_2yrs", 0).fillna(0).astype(float).clip(0, 20),
            "pub_rec": raw.get("pub_rec", 0).fillna(0).astype(float).clip(0, 20),
            "revol_util": revol_util,
            "total_acc": raw.get("total_acc", 6).fillna(6).astype(float).clip(1, 60),
            "home_ownership": raw["home_ownership"].astype(str).str.upper().map(home_map).fillna("OTHER"),
            "purpose": raw["purpose"].astype(str).str.lower().map(purpose_map).fillna("other"),
            "has_existing_loan": 0,
            "existing_loan_amount": 0.0,
            "existing_loan_remaining": 0.0,
            "existing_loan_emi": 0.0,
            "existing_loan_tenure": 0.0,
            "default": default_col,
            "affordable_emi": np.maximum(500.0, 0.50 * (annual_inc / 12.0) - monthly_debt),
        }
    )
    return out


def train_pipeline(
    data_path: Path | None = None,
    n_samples: int = 25_000,
    seed: int = 42,
    tune_trials: int = 0,
    version: str = MODEL_VERSION,
    preset: str = "standard",
    fx_rate: float = 83.5,
) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if data_path is not None:
        if preset == "lendingclub":
            raw_df = load_lendingclub_csv(data_path, fx_rate=fx_rate)
            dataset_source = f"LendingClub CSV ({data_path.name}, FX={fx_rate})"
        else:
            raw_df = pd.read_csv(data_path)
            dataset_source = f"Custom CSV ({data_path.name})"
    else:
        raw_df = generate_indian_credit_dataset(n_samples=n_samples, seed=seed)
        raw_df.to_csv(DATA_DIR / "training_data.csv", index=False)
        dataset_source = "Synthetic INR-calibrated dataset w/ nonlinear interactions (seed=42)"

    eng_df = engineer_features_dataframe(raw_df)
    X_clf = eng_df[list(DEFAULT_MODEL_FEATURES)].astype(float)
    y_clf = raw_df["default"].astype(int).values
    default_rate = float(y_clf.mean())
    print(f"Dataset: {len(raw_df):,} rows | Default rate: {default_rate * 100:.2f}% | Features: {X_clf.shape[1]}")

    idx_all = np.arange(len(raw_df))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        idx_all, y_clf, test_size=0.30, random_state=seed, stratify=y_clf
    )
    idx_cal, idx_test, y_cal, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, random_state=seed, stratify=y_temp
    )
    X_train, X_cal, X_test = X_clf.iloc[idx_train], X_clf.iloc[idx_cal], X_clf.iloc[idx_test]

    # 1. Benchmark candidate classifiers
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    comparison: list[dict[str, Any]] = []
    candidates = {
        "Logistic Regression": lambda: Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=1.0))]
        ),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=10, random_state=seed, n_jobs=-1
        ),
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.05, max_depth=6, random_state=seed
        ),
    }
    for name, factory in candidates.items():
        clf = factory()
        clf.fit(X_train, y_train)
        prob_test = clf.predict_proba(X_test)[:, 1]
        metrics = _eval_classifier_metrics(y_test, prob_test, threshold=RISK_MEDIUM_MAX)
        cv_aucs = []
        for tr_i, va_i in cv.split(X_train, y_train):
            m = factory()
            m.fit(X_train.iloc[tr_i], y_train[tr_i])
            cv_aucs.append(roc_auc_score(y_train[va_i], m.predict_proba(X_train.iloc[va_i])[:, 1]))
        comparison.append(
            {
                "model": name,
                "cv_roc_auc_mean": round(float(np.mean(cv_aucs)), 4),
                "cv_roc_auc_std": round(float(np.std(cv_aucs)), 4),
                "selected": False,
                **metrics,
            }
        )
        print(
            f"  {name:24s} | CV={np.mean(cv_aucs):.4f} | Test AUC={metrics['roc_auc']:.4f} | Brier={metrics['brier']:.4f}"
        )

    # 2. Primary XGBoost Classifier (with optional Optuna tuning)
    if tune_trials > 0:
        xgb_params = _tune_xgboost(X_train, y_train, trials=tune_trials, seed=seed)
    else:
        xgb_params = {
            "n_estimators": 550,
            "max_depth": 5,
            "learning_rate": 0.03,
            "subsample": 0.85,
            "colsample_bytree": 0.82,
            "min_child_weight": 12,
            "reg_alpha": 0.8,
            "reg_lambda": 3.0,
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "random_state": seed,
            "n_jobs": -1,
            "tree_method": "hist",
        }

    xgb_cv_aucs = []
    for tr_i, va_i in cv.split(X_train, y_train):
        m = xgb.XGBClassifier(
            **{**xgb_params, "n_estimators": max(200, int(xgb_params["n_estimators"])), "early_stopping_rounds": 30}
        )
        m.fit(X_train.iloc[tr_i], y_train[tr_i], eval_set=[(X_train.iloc[va_i], y_train[va_i])], verbose=False)
        xgb_cv_aucs.append(roc_auc_score(y_train[va_i], m.predict_proba(X_train.iloc[va_i])[:, 1]))

    xgb_clf = xgb.XGBClassifier(**{**xgb_params, "early_stopping_rounds": 40})
    xgb_clf.fit(X_train, y_train, eval_set=[(X_cal, y_cal)], verbose=False)
    best_iter = (
        int(xgb_clf.best_iteration)
        if getattr(xgb_clf, "best_iteration", None) is not None
        else int(xgb_params["n_estimators"]) - 1
    )
    booster = xgb_clf.get_booster()[: best_iter + 1]

    d_cal = xgb.DMatrix(X_cal, feature_names=list(DEFAULT_MODEL_FEATURES))
    d_test = xgb.DMatrix(X_test, feature_names=list(DEFAULT_MODEL_FEATURES))
    raw_logits_cal = booster.predict(d_cal, output_margin=True)
    raw_logits_test = booster.predict(d_test, output_margin=True)
    prob_cal_raw = _sigmoid(raw_logits_cal)
    prob_test_raw = _sigmoid(raw_logits_test)

    platt_coef, platt_intercept = _fit_platt_scaler(raw_logits_cal, y_cal)
    prob_cal_platt = _sigmoid(platt_coef * raw_logits_cal + platt_intercept)
    prob_test_platt = _sigmoid(platt_coef * raw_logits_test + platt_intercept)

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(prob_cal_raw, y_cal)
    prob_test_iso = iso.predict(prob_test_raw)

    raw_metrics = _eval_classifier_metrics(y_test, prob_test_raw, threshold=RISK_MEDIUM_MAX)
    platt_metrics = _eval_classifier_metrics(y_test, prob_test_platt, threshold=RISK_MEDIUM_MAX)
    iso_metrics = _eval_classifier_metrics(y_test, prob_test_iso, threshold=RISK_MEDIUM_MAX)

    # Auto-select between additive-preserving calibrators (Raw vs Platt) on validation Brier/ECE;
    # Isotonic is reported side-by-side for full transparency.
    cal_candidates = [
        (
            "raw",
            _eval_classifier_metrics(y_cal, prob_cal_raw, RISK_MEDIUM_MAX),
            raw_metrics,
            prob_cal_raw,
            prob_test_raw,
            1.0,
            0.0,
        ),
        (
            "platt",
            _eval_classifier_metrics(y_cal, prob_cal_platt, RISK_MEDIUM_MAX),
            platt_metrics,
            prob_cal_platt,
            prob_test_platt,
            platt_coef,
            platt_intercept,
        ),
    ]
    cal_candidates.sort(key=lambda t: (t[1]["brier"], t[1]["ece"]))
    selected_cal_type, _, selected_metrics, selected_cal_probs, selected_test_probs, sel_coef, sel_intercept = (
        cal_candidates[0]
    )

    comparison.append(
        {
            "model": "XGBoost (Raw)",
            "cv_roc_auc_mean": round(float(np.mean(xgb_cv_aucs)), 4),
            "cv_roc_auc_std": round(float(np.std(xgb_cv_aucs)), 4),
            "selected": selected_cal_type == "raw",
            **raw_metrics,
        }
    )
    comparison.append(
        {
            "model": "XGBoost + Platt Calibration",
            "cv_roc_auc_mean": round(float(np.mean(xgb_cv_aucs)), 4),
            "cv_roc_auc_std": round(float(np.std(xgb_cv_aucs)), 4),
            "selected": selected_cal_type == "platt",
            **platt_metrics,
        }
    )
    print(
        f"  XGBoost (Raw)            | CV={np.mean(xgb_cv_aucs):.4f} | Test AUC={raw_metrics['roc_auc']:.4f} | Brier={raw_metrics['brier']:.4f} | ECE={raw_metrics['ece']:.4f}"
    )
    print(
        f"  XGBoost + Platt          | CV={np.mean(xgb_cv_aucs):.4f} | Test AUC={platt_metrics['roc_auc']:.4f} | Brier={platt_metrics['brier']:.4f} | ECE={platt_metrics['ece']:.4f}"
    )
    print(
        f"  XGBoost + Isotonic       | Test AUC={iso_metrics['roc_auc']:.4f} | Brier={iso_metrics['brier']:.4f} | ECE={iso_metrics['ece']:.4f}"
    )
    print(f"  -> Auto-selected production calibrator (SHAP-additive): {selected_cal_type.upper()}")

    # 3. Conformal uncertainty for PD (global + sharper 5-bin Mondrian conditional bands)
    pd_q90 = compute_conformal_pd_quantile(y_cal, selected_cal_probs, alpha=CONFORMAL_ALPHA)
    pd_mondrian_bins = compute_mondrian_pd_bins(y_cal, selected_cal_probs, alpha=CONFORMAL_ALPHA, n_bins=5)
    pd_lows = np.array(
        [
            compute_conformal_pd_interval(p, pd_q90, mondrian_bins=pd_mondrian_bins)["pd_low"]
            for p in selected_test_probs
        ]
    )
    pd_highs = np.array(
        [
            compute_conformal_pd_interval(p, pd_q90, mondrian_bins=pd_mondrian_bins)["pd_high"]
            for p in selected_test_probs
        ]
    )
    pd_band_mean_width = float((pd_highs - pd_lows).mean())

    # 4. Global SHAP + Dependence data + parity check vs shap.TreeExplainer
    shap_sample = X_test.iloc[:1200]
    d_shap = xgb.DMatrix(shap_sample, feature_names=list(DEFAULT_MODEL_FEATURES))
    native_shap_vals = booster.predict(d_shap, pred_contribs=True)[:, :-1] * sel_coef

    explainer = shap.TreeExplainer(booster)
    lib_shap_vals = np.asarray(explainer.shap_values(shap_sample.iloc[:200])) * sel_coef
    shap_max_diff = float(np.max(np.abs(native_shap_vals[:200] - lib_shap_vals)))
    print(f"  SHAP parity max diff (200x{X_clf.shape[1]}): {shap_max_diff:.2e}")

    mean_abs_shap = np.mean(np.abs(native_shap_vals), axis=0)
    max_imp = max(float(np.max(mean_abs_shap)), 1e-6)
    global_importance = sorted(
        [
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "mean_abs_shap": round(float(val), 4),
                "relative_pct": round(float(val / max_imp * 100.0), 1),
            }
            for feat, val in zip(DEFAULT_MODEL_FEATURES, mean_abs_shap, strict=True)
        ],
        key=lambda r: r["mean_abs_shap"],
        reverse=True,
    )[:15]

    # Top-6 SHAP dependence scatter plots (140 sampled points each)
    rng_dep = np.random.default_rng(seed)
    dep_idxs = rng_dep.choice(len(shap_sample), size=min(140, len(shap_sample)), replace=False)
    shap_dependence: list[dict[str, Any]] = []
    for item in global_importance[:6]:
        fname = item["feature"]
        fcol = list(DEFAULT_MODEL_FEATURES).index(fname)
        shap_dependence.append(
            {
                "feature": fname,
                "label": item["label"],
                "points": [
                    {"x": round(float(shap_sample.iloc[i][fname]), 3), "y": round(float(native_shap_vals[i, fcol]), 4)}
                    for i in dep_idxs
                ],
            }
        )

    # 5. Fairness audit on held-out test set
    fairness_report = run_fairness_audit(raw_df.iloc[idx_test], y_test, selected_test_probs, threshold=RISK_MEDIUM_MAX)

    # 6. Drift baseline from training data
    drift_baseline = build_reference_baseline(eng_df.iloc[idx_train])

    # 7. Real Public Benchmark — UCI German Credit
    real_benchmark = benchmark_german_credit(GERMAN_CREDIT_PATH, seed=seed)
    if real_benchmark:
        print(f"  UCI German Credit benchmark complete ({real_benchmark['rows']} rows).")

    # 8. Curves, Confusion Matrices & Threshold Sweep
    fpr, tpr, _ = roc_curve(y_test, selected_test_probs)
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, selected_test_probs)
    cm_medium = confusion_matrix(y_test, (selected_test_probs >= RISK_MEDIUM_MAX).astype(int)).tolist()
    cm_reject = confusion_matrix(y_test, (selected_test_probs >= RISK_REJECT_THRESHOLD).astype(int)).tolist()

    threshold_sweep = []
    for thr in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70]:
        pred = (selected_test_probs >= thr).astype(int)
        threshold_sweep.append(
            {
                "threshold": thr,
                "flag_rate_pct": round(float(pred.mean() * 100.0), 1),
                "approval_rate_pct": round(float((1.0 - pred.mean()) * 100.0), 1),
                "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
            }
        )

    # 9. Leak-free Affordable-EMI Regressor + Conformal 90% Interval
    X_emi = eng_df[list(AFFORDABLE_EMI_FEATURES)].astype(float)
    y_emi_raw = raw_df["affordable_emi"].astype(float).values
    y_emi_log = np.log1p(y_emi_raw)
    emi_model = xgb.XGBRegressor(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.5,
        reg_lambda=2.0,
        objective="reg:squarederror",
        early_stopping_rounds=30,
        random_state=seed,
        n_jobs=-1,
        tree_method="hist",
    )
    emi_model.fit(
        X_emi.iloc[idx_train], y_emi_log[idx_train], eval_set=[(X_emi.iloc[idx_cal], y_emi_log[idx_cal])], verbose=False
    )
    emi_best_iter = int(emi_model.best_iteration) if getattr(emi_model, "best_iteration", None) is not None else 399
    emi_booster = emi_model.get_booster()[: emi_best_iter + 1]

    emi_pred_cal = np.maximum(
        0.0,
        np.expm1(emi_booster.predict(xgb.DMatrix(X_emi.iloc[idx_cal], feature_names=list(AFFORDABLE_EMI_FEATURES)))),
    )
    emi_pred_test = np.maximum(
        0.0,
        np.expm1(emi_booster.predict(xgb.DMatrix(X_emi.iloc[idx_test], feature_names=list(AFFORDABLE_EMI_FEATURES)))),
    )
    emi_actual_test = y_emi_raw[idx_test]

    emi_q90 = compute_conformal_emi_quantile(y_emi_raw[idx_cal], emi_pred_cal, alpha=CONFORMAL_ALPHA)
    emi_cov = evaluate_conformal_coverage(
        emi_actual_test, np.maximum(0.0, emi_pred_test - emi_q90), emi_pred_test + emi_q90
    )
    emi_mae = float(mean_absolute_error(emi_actual_test, emi_pred_test))
    emi_rmse = float(math.sqrt(mean_squared_error(emi_actual_test, emi_pred_test)))
    emi_r2 = float(r2_score(emi_actual_test, emi_pred_test))
    emi_mape = float(np.mean(np.abs(emi_actual_test - emi_pred_test) / np.maximum(emi_actual_test, 1.0)) * 100.0)
    print(
        f"  EMI Regressor | R²={emi_r2:.4f} | MAE=₹{emi_mae:,.0f} | 90% Conformal q=±₹{emi_q90:,.0f} (cov={emi_cov['empirical_coverage'] * 100:.1f}%)"
    )

    rng_plot = np.random.default_rng(seed)
    scat_idx = rng_plot.choice(len(emi_actual_test), size=min(120, len(emi_actual_test)), replace=False)
    emi_scatter = [
        {"actual": round(float(emi_actual_test[i]), 0), "predicted": round(float(emi_pred_test[i]), 0)}
        for i in scat_idx
    ]

    # 10. Save Active + Versioned Registry Artifacts (zero pickle)
    booster.save_model(str(DEFAULT_MODEL_PATH))
    emi_booster.save_model(str(EMI_MODEL_PATH))

    trained_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    metadata = {
        "model_version": version,
        "trained_at": trained_at,
        "dataset_source": dataset_source,
        "dataset_rows": int(len(raw_df)),
        "train_rows": int(len(idx_train)),
        "calibration_rows": int(len(idx_cal)),
        "test_rows": int(len(idx_test)),
        "default_rate_pct": round(default_rate * 100.0, 2),
        "xgboost_version": xgb.__version__,
        "serialization_format": "UBJSON (.ubj) — pickle-free",
        "best_iteration": best_iter,
        "optuna_trials": int(tune_trials),
        "hyperparameters": {k: v for k, v in xgb_params.items() if k not in {"n_jobs", "random_state"}},
        "default_features": list(DEFAULT_MODEL_FEATURES),
        "emi_features": list(AFFORDABLE_EMI_FEATURES),
        "calibration": {"type": selected_cal_type, "coef": round(sel_coef, 6), "intercept": round(sel_intercept, 6)},
        "platt_calibration": {"coef": round(sel_coef, 6), "intercept": round(sel_intercept, 6)},
        "conformal": {
            "alpha": CONFORMAL_ALPHA,
            "method": "mondrian_5bin_split_conformal",
            "pd_quantile_90": round(pd_q90, 4),
            "pd_mondrian_bins": pd_mondrian_bins,
            "pd_mean_band_width_pct": round(pd_band_mean_width * 100.0, 2),
            "emi_quantile_90": round(emi_q90, 2),
            "emi_empirical_coverage_pct": round(emi_cov["empirical_coverage"] * 100.0, 1),
        },
        "shap_verification": {
            "method": "XGBoost native pred_contribs=True cross-checked against shap.TreeExplainer",
            "samples_checked": 200,
            "max_abs_diff": float(f"{shap_max_diff:.2e}"),
        },
        "policy_thresholds": {
            "low_max": RISK_LOW_MAX,
            "medium_max": RISK_MEDIUM_MAX,
            "reject_min": RISK_REJECT_THRESHOLD,
            "safe_foir": SAFE_FOIR_LIMIT,
        },
        "drift_baseline": drift_baseline,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    metrics_payload = {
        "metadata": {k: v for k, v in metadata.items() if k != "drift_baseline"},
        "model_comparison": comparison,
        "primary_metrics": selected_metrics,
        "calibration_comparison": {
            "selected": selected_cal_type,
            "raw": {"brier": raw_metrics["brier"], "log_loss": raw_metrics["log_loss"], "ece": raw_metrics["ece"]},
            "platt": {
                "brier": platt_metrics["brier"],
                "log_loss": platt_metrics["log_loss"],
                "ece": platt_metrics["ece"],
            },
            "isotonic": {"brier": iso_metrics["brier"], "log_loss": iso_metrics["log_loss"], "ece": iso_metrics["ece"]},
            "curve_raw": _calibration_curve_points(y_test, prob_test_raw),
            "curve_platt": _calibration_curve_points(y_test, prob_test_platt),
        },
        "roc_curve": _downsample_curve(fpr, tpr, max_points=65),
        "pr_curve": _downsample_curve(rec_curve, prec_curve, max_points=65),
        "confusion_matrix_medium": cm_medium,
        "confusion_matrix_reject": cm_reject,
        "threshold_sweep": threshold_sweep,
        "global_shap_importance": global_importance,
        "shap_dependence": shap_dependence,
        "fairness": fairness_report,
        "real_benchmark": real_benchmark,
        "emi_regressor": {
            "mae": round(emi_mae, 2),
            "rmse": round(emi_rmse, 2),
            "r2": round(emi_r2, 4),
            "mape_pct": round(emi_mape, 2),
            "conformal_q90": round(emi_q90, 2),
            "conformal_coverage_pct": round(emi_cov["empirical_coverage"] * 100.0, 1),
            "scatter": emi_scatter,
            "feature_count": len(AFFORDABLE_EMI_FEATURES),
            "leak_free_note": "Excludes loan_amnt, installment, and all derived repayment ratios.",
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    ver_dir = MODELS_REGISTRY_DIR / f"v{version}"
    ver_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(ver_dir / "default_model.ubj"))
    emi_booster.save_model(str(ver_dir / "emi_model.ubj"))
    (ver_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (ver_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved v{version} artifacts to {ARTIFACTS_DIR} and {ver_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CrediLens v3.0 ML models.")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--preset", type=str, choices=["standard", "lendingclub"], default="standard")
    parser.add_argument("--fx-rate", type=float, default=83.5)
    parser.add_argument("--samples", type=int, default=25_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tune-trials", type=int, default=0)
    parser.add_argument("--version", type=str, default=MODEL_VERSION)
    args = parser.parse_args()
    train_pipeline(
        data_path=args.data,
        n_samples=args.samples,
        seed=args.seed,
        tune_trials=args.tune_trials,
        version=args.version,
        preset=args.preset,
        fx_rate=args.fx_rate,
    )


if __name__ == "__main__":
    main()
