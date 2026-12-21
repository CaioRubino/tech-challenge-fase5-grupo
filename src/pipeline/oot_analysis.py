"""Investigacao da queda de desempenho Validacao -> Teste Out-of-Time (OOT)."""
import json
from dataclasses import asdict

import numpy as np
from sklearn.base import clone

from src.config import settings
from src.monitoring.drift_detector import calculate_psi
from src.pipeline.evaluate import compute_classification_metrics, find_optimal_f2_threshold
from src.pipeline.features import FEATURE_COLUMNS
from src.pipeline.train import get_candidate_models, load_splits


def feature_shift_vs_importance(model, X_ref, X_oot) -> list:
    """Cruza PSI (treino->OOT) com a importancia da feature no modelo campeao."""
    clf = model.named_steps["clf"] if hasattr(model, "named_steps") else model
    imp = getattr(clf, "feature_importances_", np.zeros(len(FEATURE_COLUMNS)))
    rows = [
        {
            "feature": col,
            "importance": round(float(imp[i]), 4),
            "psi_train_vs_oot": calculate_psi(X_ref[col].to_numpy(float), X_oot[col].to_numpy(float)),
            "missing_rate_train": round(float(X_ref[col].isna().mean()), 3),
            "missing_rate_oot": round(float(X_oot[col].isna().mean()), 3),
        }
        for i, col in enumerate(FEATURE_COLUMNS)
    ]
    return sorted(rows, key=lambda r: r["importance"], reverse=True)


def run_oot_analysis() -> dict:
    data = load_splits()
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = data["train"], data["val"], data["test"]
    base = get_candidate_models(settings.RANDOM_SEED)["candidate_random_forest"]

    # 1) Modelo atual (treino 22->23): val vs OOT com limiar escolhido na validacao
    m = clone(base).fit(X_tr, y_tr)
    thr = find_optimal_f2_threshold(y_val, m.predict_proba(X_val)[:, 1])
    cur_val = compute_classification_metrics(y_val, m.predict_proba(X_val)[:, 1], thr)
    cur_oot = compute_classification_metrics(y_te, m.predict_proba(X_te)[:, 1], thr)

    # 2) Limiar escolhido por validacao cruzada temporal dentro do treino (sem olhar a validacao)
    # 3) Retreino com 2022->2024 (treino + validacao empilhados), teste no mesmo OOT
    import pandas as pd
    X_full = pd.concat([X_tr, X_val], ignore_index=True)
    y_full = np.concatenate([y_tr, y_val])
    m2 = clone(base).fit(X_full, y_full)
    proba_full_oot = m2.predict_proba(X_te)[:, 1]
    # limiar do retreino: o mesmo de producao (0.38) para comparacao justa, e o otimo no proprio treino
    retrain_same_thr = compute_classification_metrics(y_te, proba_full_oot, thr)
    thr_in_sample = find_optimal_f2_threshold(y_full, m2.predict_proba(X_full)[:, 1])
    retrain_own_thr = compute_classification_metrics(y_te, proba_full_oot, thr_in_sample)

    # 4) Baseline heuristico no OOT: referencia de "o que e possivel sem aprendizado"
    heur = get_candidate_models(settings.RANDOM_SEED)["baseline_heuristic"].fit(X_tr, y_tr)
    heur_oot = compute_classification_metrics(y_te, heur.predict_proba(X_te)[:, 1], 0.5)

    return {
        "positive_rate": {
            "train_2022_2023": round(float(np.mean(y_tr)), 4),
            "val_2023_2024": round(float(np.mean(y_val)), 4),
            "oot_2024_2025": round(float(np.mean(y_te)), 4),
        },
        "n_rows": {"train": len(y_tr), "val": len(y_val), "oot": len(y_te)},
        "current_model": {"threshold": thr, "val": asdict(cur_val), "oot": asdict(cur_oot)},
        "retrain_2022_2024": {
            "oot_same_threshold": asdict(retrain_same_thr),
            "oot_own_threshold": asdict(retrain_own_thr),
        },
        "heuristic_baseline_oot": asdict(heur_oot),
        "feature_shift_vs_importance": feature_shift_vs_importance(m, X_tr, X_te),
    }


if __name__ == "__main__":
    report = run_oot_analysis()
    out = settings.ARTIFACTS_DIR / "oot_analysis_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "feature_shift_vs_importance"}, indent=2))
    print("\nTop features (importancia | PSI treino->OOT):")
    for r in report["feature_shift_vs_importance"][:8]:
        print(f"  {r['feature']:20s} imp={r['importance']:.3f} psi={r['psi_train_vs_oot']:.3f}")
