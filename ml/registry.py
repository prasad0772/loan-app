"""ModelBundle loader and multi-version Model Registry with shadow scoring support."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb

from ml.config import (
    AFFORDABLE_EMI_FEATURES,
    BASE_DIR,
    DEFAULT_MODEL_FEATURES,
    DEFAULT_MODEL_PATH,
    EMI_MODEL_PATH,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_VERSION,
)
from ml.decision_engine import evaluate_application
from ml.explain import explain_prediction
from ml.features import build_emi_feature_matrix, build_feature_matrix
from ml.uncertainty import compute_conformal_pd_interval, compute_emi_interval


class LoadedModel:
    """Thread-safe container for one native XGBoost classifier + EMI regressor version."""

    def __init__(
        self,
        default_path: Path,
        emi_path: Path,
        metadata: dict[str, Any],
        metrics: dict[str, Any] | None = None,
    ) -> None:
        if not default_path.exists() or not emi_path.exists():
            raise FileNotFoundError(f"Model artifact(s) missing: {default_path}, {emi_path}")

        self.default_path = default_path
        self.emi_path = emi_path
        self.default_booster = xgb.Booster()
        self.default_booster.load_model(str(default_path))

        self.emi_booster = xgb.Booster()
        self.emi_booster.load_model(str(emi_path))

        self.metadata = metadata
        self.metrics = metrics or {}

        cal = metadata.get("calibration", metadata.get("platt_calibration", {}))
        self.calibrator_type = str(cal.get("type", "platt"))
        self.platt_coef = float(cal.get("coef", metadata.get("platt_calibration", {}).get("coef", 1.0)))
        self.platt_intercept = float(cal.get("intercept", metadata.get("platt_calibration", {}).get("intercept", 0.0)))

        conformal = metadata.get("conformal", {})
        self.pd_conformal_q = float(conformal.get("pd_quantile_90", 0.14))
        self.pd_mondrian_bins: list[dict[str, float]] = list(conformal.get("pd_mondrian_bins", []))
        self.emi_conformal_q = float(conformal.get("emi_quantile_90", 2500.0))

        self.default_features = tuple(metadata.get("default_features", DEFAULT_MODEL_FEATURES))
        self.emi_features = tuple(metadata.get("emi_features", AFFORDABLE_EMI_FEATURES))
        self.version = str(metadata.get("model_version", MODEL_VERSION))

    def score(self, application: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Score one application with calibrated PD, conformal intervals, TreeSHAP, pricing, and policy."""
        X_clf = build_feature_matrix(application, feature_names=self.default_features)

        use_coef = self.platt_coef if self.calibrator_type in {"platt", "raw"} else 1.0
        use_intercept = self.platt_intercept if self.calibrator_type in {"platt", "raw"} else 0.0
        if self.calibrator_type == "raw":
            use_coef, use_intercept = 1.0, 0.0

        explanation = explain_prediction(
            booster=self.default_booster,
            feature_df=X_clf,
            platt_coef=use_coef,
            platt_intercept=use_intercept,
            top_k=12,
        )

        # Predict leak-free affordable EMI
        X_emi = build_emi_feature_matrix(application)
        d_emi = xgb.DMatrix(X_emi, feature_names=list(self.emi_features))
        emi_log_pred = float(self.emi_booster.predict(d_emi)[0])
        ml_predicted_emi = float(max(0.0, np.expm1(np.clip(emi_log_pred, -5.0, 15.0))))

        pd_interval = compute_conformal_pd_interval(
            explanation["calibrated_pd"],
            self.pd_conformal_q,
            mondrian_bins=self.pd_mondrian_bins or None,
        )
        emi_interval = compute_emi_interval(ml_predicted_emi, self.emi_conformal_q)

        result = evaluate_application(
            application=application,
            calibrated_pd=explanation["calibrated_pd"],
            ml_predicted_emi=ml_predicted_emi,
            pd_interval=pd_interval,
            emi_interval=emi_interval,
            explanation=explanation,
        )
        return result, explanation

    def score_batch(self, X_clf_df, X_emi_df) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized batch scoring returning (calibrated_pd, pred_emi, contribs_matrix)."""
        d_clf = xgb.DMatrix(X_clf_df, feature_names=list(self.default_features))
        contribs = self.default_booster.predict(d_clf, pred_contribs=True)
        raw_logits = contribs.sum(axis=1)

        coef = self.platt_coef if self.calibrator_type == "platt" else 1.0
        intercept = self.platt_intercept if self.calibrator_type == "platt" else 0.0
        cal_logits = np.clip(raw_logits * coef + intercept, -30.0, 30.0)
        cal_probs = 1.0 / (1.0 + np.exp(-cal_logits))

        d_emi = xgb.DMatrix(X_emi_df, feature_names=list(self.emi_features))
        emi_preds = np.maximum(0.0, np.expm1(np.clip(self.emi_booster.predict(d_emi), -5.0, 15.0)))
        return cal_probs, emi_preds, contribs[:, :-1] * coef


class ModelRegistry:
    """Manages active and optional shadow model bundles with safe hot-reload."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        if not DEFAULT_MODEL_PATH.exists() or not EMI_MODEL_PATH.exists() or not METADATA_PATH.exists():
            raise FileNotFoundError("Trained model artifacts not found in 'artifacts/'. Run `python train.py` first.")
        meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}
        self.active = LoadedModel(DEFAULT_MODEL_PATH, EMI_MODEL_PATH, meta, metrics)
        self.shadow: LoadedModel | None = None

    @property
    def version(self) -> str:
        return self.active.version

    @property
    def metadata(self) -> dict[str, Any]:
        return self.active.metadata

    @property
    def metrics(self) -> dict[str, Any]:
        return self.active.metrics

    @property
    def default_features(self) -> tuple[str, ...]:
        return self.active.default_features

    @property
    def default_booster(self) -> xgb.Booster:
        return self.active.default_booster

    @property
    def platt_coef(self) -> float:
        return self.active.platt_coef

    @property
    def platt_intercept(self) -> float:
        return self.active.platt_intercept

    def score(self, application: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        with self._lock:
            return self.active.score(application)

    def score_shadow(self, application: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
        """Score application silently with the shadow model; failures never affect production."""
        with self._lock:
            shadow = self.shadow
        if shadow is None:
            return None, None
        try:
            res, _ = shadow.score(application)
            return shadow.version, {
                "version": shadow.version,
                "decision": res["decision"],
                "risk_pct": res["risk_pct"],
                "offered_apr_pct": res.get("offered_apr_pct"),
            }
        except Exception:
            return None, None

    def activate_from_record(self, record) -> None:
        """Hot-load a ModelVersion ORM row as the active model."""
        def_p = Path(record.default_model_path)
        emi_p = Path(record.emi_model_path)
        if not def_p.is_absolute():
            def_p = BASE_DIR / def_p
        if not emi_p.is_absolute():
            emi_p = BASE_DIR / emi_p
        loaded = LoadedModel(def_p, emi_p, record.metadata_json, record.metrics_json)
        with self._lock:
            self.active = loaded

    def set_shadow_from_record(self, record: Any | None) -> None:
        if record is None:
            with self._lock:
                self.shadow = None
            return
        def_p = Path(record.default_model_path)
        emi_p = Path(record.emi_model_path)
        if not def_p.is_absolute():
            def_p = BASE_DIR / def_p
        if not emi_p.is_absolute():
            emi_p = BASE_DIR / emi_p
        loaded = LoadedModel(def_p, emi_p, record.metadata_json, record.metrics_json)
        with self._lock:
            self.shadow = loaded
