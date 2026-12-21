"""Componentes de inferencia compartilhados por API, Streamlit, testes e monitoramento."""
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.api.schemas import StudentIndicatorsInput
from src.config import settings
from src.pipeline.features import FEATURE_COLUMNS


@lru_cache(maxsize=1)
def load_champion_bundle():
    model_path = settings.ARTIFACTS_DIR / "champion_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Artefato do modelo nao encontrado em {model_path}")
    return joblib.load(model_path)


def build_feature_row(payload: StudentIndicatorsInput) -> pd.DataFrame:
    pedra_ant = payload.pedra_anterior_ord if payload.pedra_anterior_ord is not None else np.nan
    delta_pedra = (payload.pedra_ord - payload.pedra_anterior_ord) if payload.pedra_anterior_ord is not None else 0.0

    row = {
        "fase_num": payload.fase_num,
        "idade": payload.idade,
        "anos_na_ong": payload.anos_na_ong,
        "defasagem": payload.defasagem,
        "inde": payload.inde,
        "iaa": payload.iaa,
        "ieg": payload.ieg,
        "ips": payload.ips,
        "ida": payload.ida,
        "ipv": payload.ipv,
        "ian": payload.ian,
        "mat": payload.mat,
        "por": payload.por,
        "ing": payload.ing if payload.ing is not None else np.nan,
        "tem_nota_ing": 1.0 if payload.ing is not None else 0.0,
        "pedra_ord": payload.pedra_ord,
        "pedra_anterior_ord": pedra_ant,
        "delta_pedra_1y": delta_pedra,
        "delta_inde_1y": payload.delta_inde_1y,
        "gap_iaa_ida": payload.iaa - payload.ida,
        "gap_ieg_ida": payload.ieg - payload.ida,
        "media_psico": float(np.mean([payload.ips, payload.ipv])),
        "escola_publica": payload.escola_publica,
    }
    return pd.DataFrame([row])[FEATURE_COLUMNS].astype("float64")


def priority_level(proba: float, flagged: bool) -> str:
    if proba >= 0.65:
        return "ALTA (Priorizar acolhimento psicopedagogico)"
    if flagged:
        return "MODERADA (Acompanhamento preventivo recomendado)"
    return "BAIXA (Manter acompanhamento regular)"


def top_global_factors(model, x_row: pd.DataFrame, top_n: int = 5) -> list:
    """Importancias globais do modelo de arvore, com o valor do estudante para cada fator."""
    clf = model.named_steps["clf"] if hasattr(model, "named_steps") else model
    if not hasattr(clf, "feature_importances_"):
        return []
    importances = clf.feature_importances_
    factors = []
    for idx in np.argsort(importances)[::-1][:top_n]:
        fname = FEATURE_COLUMNS[idx]
        value = x_row[fname].iloc[0]
        factors.append({
            "feature": fname,
            "importance": round(float(importances[idx]), 4),
            "student_value": round(float(value), 3) if not np.isnan(value) else -1.0,
        })
    return factors
