import json
from dataclasses import asdict
from typing import Dict, Tuple

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from mlflow.models import infer_signature
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import settings
from src.pipeline.evaluate import (
    compute_classification_metrics,
    evaluate_oot_degradation,
    evaluate_quality_gate,
    find_optimal_f2_threshold,
    save_quality_gate_report,
)
from src.pipeline.features import FEATURE_COLUMNS, build_longitudinal_datasets

BASELINE_NAME = "baseline_heuristic"


class HeuristicRiskBaseline(BaseEstimator, ClassifierMixin):
    """Baseline deterministico baseado na regra atual de corte da ONG (INDE < 6.8 ou Quartzo)."""

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        inde = X["inde"].fillna(7.0).values
        pedra = X["pedra_ord"].fillna(3.0).values
        score = np.clip((7.5 - inde) / 3.0, 0.05, 0.95)
        score = np.where((inde < 6.8) | (pedra <= 1.0), np.maximum(score, 0.65), score)
        return np.vstack([1.0 - score, score]).T

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def get_candidate_models(seed: int) -> Dict[str, BaseEstimator]:
    return {
        BASELINE_NAME: HeuristicRiskBaseline(),
        "baseline_logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=seed)),
        ]),
        "candidate_random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                max_depth=5,
                min_samples_leaf=10,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=-1,
            )),
        ]),
        "candidate_hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.04,
            max_depth=3,
            min_samples_leaf=15,
            l2_regularization=2.0,
            class_weight="balanced",
            random_state=seed,
        ),
    }


def load_splits():
    """Carrega os splits temporais e devolve (X, y) por janela."""
    splits, _ = build_longitudinal_datasets()
    return {
        name: (df[FEATURE_COLUMNS].astype("float64"), df["target"].values)
        for name, df in splits.items()
    }


def fit_and_evaluate(model_name: str, model, data: dict) -> dict:
    """Treina um modelo, avalia em val/OOT e registra tudo no MLflow (rastreamento isolado do restante)."""
    X_train, y_train = data["train"]
    X_val, y_val = data["val"]
    X_test, y_test = data["test"]

    with mlflow.start_run(run_name=model_name) as run:
        model.fit(X_train, y_train)
        val_proba = model.predict_proba(X_val)[:, 1]
        thr = 0.50 if model_name == BASELINE_NAME else find_optimal_f2_threshold(y_val, val_proba)
        val_metrics = compute_classification_metrics(y_val, val_proba, thr)
        test_metrics = compute_classification_metrics(y_test, model.predict_proba(X_test)[:, 1], thr)

        mlflow.set_tag("model_role", "baseline" if "baseline" in model_name else "candidate")
        mlflow.set_tag("train_window", "2022->2023")
        mlflow.set_tag("val_window", "2023->2024")
        mlflow.set_tag("test_oot_window", "2024->2025")
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("optimal_threshold_f2", thr)
        mlflow.log_param("n_features", len(FEATURE_COLUMNS))
        for k, v in asdict(val_metrics).items():
            mlflow.log_metric(f"val_{k}", v)
        for k, v in asdict(test_metrics).items():
            mlflow.log_metric(f"test_oot_{k}", v)

        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=infer_signature(X_train, model.predict_proba(X_train)),
            input_example=X_train.head(3),
            serialization_format="cloudpickle",
        )
        return {"run_id": run.info.run_id, "val": val_metrics, "test_oot": test_metrics, "model": model}


def select_champion(results: Dict[str, dict]) -> str:
    """Escolhe o campeao pela PR-AUC de validacao entre candidatos e a regressao logistica."""
    candidates = [k for k in results if k.startswith("candidate_") or k == "baseline_logistic_regression"]
    return max(candidates, key=lambda k: results[k]["val"].pr_auc)


def build_gate_report(champion_name: str, results: Dict[str, dict]) -> Tuple[bool, dict]:
    champion, baseline = results[champion_name], results[BASELINE_NAME]
    approved, checks = evaluate_quality_gate(champion["val"], baseline["val"])
    report = {
        "champion_model": champion_name,
        "champion_run_id": champion["run_id"],
        "approved": approved,
        "checks": checks,
        "oot_degradation": evaluate_oot_degradation(champion["val"], champion["test_oot"]),
        "val_metrics": asdict(champion["val"]),
        "test_oot_metrics": asdict(champion["test_oot"]),
        "baseline_val_metrics": asdict(baseline["val"]),
    }
    return approved, report


def save_champion_bundle(champion_name: str, champion: dict) -> None:
    bundle = {
        "model": champion["model"],
        "model_name": champion_name,
        "model_version": settings.MODEL_VERSION,
        "threshold": champion["val"].threshold,
        "feature_columns": FEATURE_COLUMNS,
        "run_id": champion["run_id"],
        "val_metrics": asdict(champion["val"]),
        "test_oot_metrics": asdict(champion["test_oot"]),
    }
    joblib.dump(bundle, settings.ARTIFACTS_DIR / "champion_model.joblib")


def run_training_pipeline():
    data = load_splits()
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)

    results = {
        name: fit_and_evaluate(name, model, data)
        for name, model in get_candidate_models(settings.RANDOM_SEED).items()
    }
    champion_name = select_champion(results)
    approved, gate_report = build_gate_report(champion_name, results)

    settings.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    save_quality_gate_report(gate_report, settings.ARTIFACTS_DIR / "quality_gate_report.json")
    if approved:
        save_champion_bundle(champion_name, results[champion_name])
    return results, gate_report


def _print_summary(results: Dict[str, dict], gate_report: dict) -> None:
    print("\n=== COMPARATIVO (VALIDACAO 2023->2024 | TESTE OOT 2024->2025) ===")
    for name, info in results.items():
        v, t = info["val"], info["test_oot"]
        print(
            f"{name:34s} | VAL PR-AUC={v.pr_auc:.4f} ROC-AUC={v.roc_auc:.4f} F2={v.f2:.4f} "
            f"Rec={v.recall:.4f} Prec={v.precision:.4f} (thr={v.threshold}) "
            f"|| OOT PR-AUC={t.pr_auc:.4f} ROC-AUC={t.roc_auc:.4f} Rec={t.recall:.4f}"
        )
    print("\n=== QUALITY GATE REPORT ===")
    print(json.dumps(gate_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _print_summary(*run_training_pipeline())
