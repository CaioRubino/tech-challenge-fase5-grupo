import time
from fastapi import FastAPI, HTTPException

from src.config import settings
from src.api.schemas import StudentIndicatorsInput, PredictionResponse
from src.monitoring.continuous import run_continuous_monitoring
from src.monitoring.drift_detector import log_prediction_event
from src.serving.inference import (  # noqa: F401  (reexportados: usados por Streamlit e testes)
    build_feature_row,
    load_champion_bundle,
    priority_level,
    top_global_factors,
)


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.MODEL_VERSION,
    description=(
        "API de apoio a decisao psicopedagogica da Associacao Passos Magicos. "
        "Estima a probabilidade de necessidade de acompanhamento adicional no proximo ciclo letivo."
    ),
)


@app.get("/health")
def health_check():
    bundle = load_champion_bundle()
    return {
        "status": "healthy",
        "model_name": bundle["model_name"],
        "model_version": bundle["model_version"],
        "run_id": bundle["run_id"],
        "threshold": bundle["threshold"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_student_risk(payload: StudentIndicatorsInput):
    start = time.perf_counter()
    try:
        bundle = load_champion_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    X_row = build_feature_row(payload)
    model = bundle["model"]
    threshold = float(bundle["threshold"])
    proba = float(model.predict_proba(X_row)[0, 1])
    flag = proba >= threshold

    prioridade = priority_level(proba, flag)
    top_factors = top_global_factors(model, X_row)

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    resp = PredictionResponse(
        necessita_acompanhamento_adicional=flag,
        probabilidade_risco=round(proba, 4),
        nivel_prioridade=prioridade,
        threshold_aplicado=threshold,
        principais_fatores=top_factors,
        aviso_uso_responsavel=(
            "Sinal estatistico de apoio a investigacao pedagogica. "
            "Nao substitui avaliacao humana multidisciplinar (Human-in-the-Loop)."
        ),
        model_name=bundle["model_name"],
        model_version=bundle["model_version"],
        latency_ms=latency_ms,
    )
    log_prediction_event(payload.model_dump(), resp.model_dump())
    return resp


@app.get("/monitoring/drift")
def monitoring_drift():
    """Executa a auditoria de drift sobre a janela movel do log de inferencias e registra no historico."""
    report = run_continuous_monitoring()
    return report
