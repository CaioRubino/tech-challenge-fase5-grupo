"""Monitoramento continuo: janela movel sobre o log de inferencias + historico de auditorias."""
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

from src.api.schemas import StudentIndicatorsInput
from src.config import settings
from src.monitoring.drift_detector import run_drift_audit
from src.pipeline.features import FEATURE_COLUMNS
from src.serving.inference import build_feature_row

logger = logging.getLogger("passos_magicos.monitoring")

LOG_FILE = "inference_audit_log.jsonl"
HISTORY_FILE = "drift_history.jsonl"


def read_inference_log(log_path: Optional[Path] = None, window_size: Optional[int] = None) -> List[dict]:
    """Le os ultimos `window_size` eventos do log JSONL (ignora linhas corrompidas)."""
    path = log_path or (settings.ARTIFACTS_DIR / LOG_FILE)
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    size = window_size or settings.MONITOR_WINDOW_SIZE
    return records[-size:]


def records_to_feature_frame(records: List[dict]) -> pd.DataFrame:
    """Reaproveita a mesma engenharia de features da API para evitar divergencia treino/servico."""
    rows = []
    for rec in records:
        try:
            payload = StudentIndicatorsInput(**rec["input"])
        except Exception:
            continue
        rows.append(build_feature_row(payload))
    if not rows:
        return pd.DataFrame(columns=FEATURE_COLUMNS)
    return pd.concat(rows, ignore_index=True)


def summarize_operations(records: List[dict]) -> dict:
    """Metricas operacionais da janela: volume atendido e latencia (p50/p95/max) da API."""
    lat = sorted(r["output"]["latency_ms"] for r in records if "output" in r and "latency_ms" in r["output"])
    if not lat:
        return {"volume": len(records), "latency_ms_p50": None, "latency_ms_p95": None, "latency_ms_max": None}

    def pct(q: float) -> float:
        return round(lat[min(len(lat) - 1, int(q * len(lat)))], 2)

    return {"volume": len(records), "latency_ms_p50": pct(0.50), "latency_ms_p95": pct(0.95), "latency_ms_max": round(lat[-1], 2)}


def run_continuous_monitoring(
    log_path: Optional[Path] = None,
    history_path: Optional[Path] = None,
    reference_df: Optional[pd.DataFrame] = None,
) -> dict:
    """Audita a janela recente contra a base de referencia e anexa o resultado ao historico."""
    records = read_inference_log(log_path)
    frame = records_to_feature_frame(records)

    if len(frame) < settings.MONITOR_MIN_RECORDS:
        logger.warning("Janela com %d registros (minimo %d): auditoria de drift adiada", len(frame), settings.MONITOR_MIN_RECORDS)
        return {
            "status": "DADOS_INSUFICIENTES",
            "records_in_window": len(frame),
            "min_records_required": settings.MONITOR_MIN_RECORDS,
        }

    ref = reference_df if reference_df is not None else pd.read_parquet(settings.REFERENCE_DIR / "reference_train.parquet")
    report = run_drift_audit(ref, frame, f"janela_movel_ultimas_{len(frame)}_inferencias")
    probas = [r["output"]["probabilidade_risco"] for r in records if "output" in r]
    report["status"] = "RETREINAR" if report["retrain_triggered"] else "OK"
    report["records_in_window"] = len(frame)
    report["operations"] = summarize_operations(records)
    report["mean_predicted_risk"] = round(float(sum(probas) / len(probas)), 4) if probas else None
    report["positive_rate"] = round(
        float(sum(bool(r["output"].get("necessita_acompanhamento_adicional")) for r in records if "output" in r) / max(len(probas), 1)), 4
    )

    hist = history_path or (settings.ARTIFACTS_DIR / HISTORY_FILE)
    hist.parent.mkdir(parents=True, exist_ok=True)
    summary = {k: report[k] for k in (
        "timestamp_utc", "status", "records_in_window", "severe_drift_count", "moderate_drift_count",
        "severe_features", "mean_predicted_risk", "positive_rate",
    )}
    summary["operations"] = report["operations"]
    if report["status"] == "RETREINAR":
        logger.error("ALERTA: drift severo em %s -> retreino recomendado", report["severe_features"])
    with open(hist, "a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return report


def read_history(history_path: Optional[Path] = None) -> List[dict]:
    hist = history_path or (settings.ARTIFACTS_DIR / HISTORY_FILE)
    if not hist.exists():
        return []
    return [json.loads(line) for line in hist.read_text(encoding="utf-8").splitlines() if line.strip()]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    result = run_continuous_monitoring()
    print(json.dumps({k: v for k, v in result.items() if k != "features"}, indent=2, ensure_ascii=False))
    # --fail-on-retrain: encerra com codigo 1 (o GitHub Actions marca o job como falho e notifica por e-mail)
    if "--fail-on-retrain" in sys.argv and result.get("status") == "RETREINAR":
        sys.exit(1)
