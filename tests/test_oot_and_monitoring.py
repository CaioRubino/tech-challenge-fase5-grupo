import json

import numpy as np
import pandas as pd

from src.config import settings
from src.monitoring import continuous
from src.pipeline.evaluate import ModelMetrics, evaluate_oot_degradation
from src.pipeline.features import FEATURE_COLUMNS


def _metrics(pr, roc, rec):
    return ModelMetrics(pr_auc=pr, roc_auc=roc, f1=0, f2=0, precision=0, recall=rec,
                        brier_score=0, threshold=0.38, tn=0, fp=0, fn=0, tp=0)


def test_oot_degradation_flags_large_drop():
    out = evaluate_oot_degradation(_metrics(0.50, 0.82, 0.78), _metrics(0.23, 0.55, 0.46))
    assert out["status"] == "ALERTA_DEGRADACAO_OOT"
    assert set(out["degraded_metrics"]) == {"pr_auc", "roc_auc", "recall"}


def test_oot_degradation_ok_within_tolerance():
    out = evaluate_oot_degradation(_metrics(0.50, 0.82, 0.78), _metrics(0.45, 0.78, 0.70))
    assert out["status"] == "OK"


def test_quality_gate_report_exposes_oot_degradation():
    report = json.loads((settings.ARTIFACTS_DIR / "quality_gate_report.json").read_text(encoding="utf-8"))
    assert "oot_degradation" in report
    assert report["oot_degradation"]["status"] in {"OK", "ALERTA_DEGRADACAO_OOT"}


def _fake_event(i):
    return {"input": {"fase_num": 3.0, "idade": 13.0 + i % 3, "anos_na_ong": 2.0, "defasagem": -1.0, "inde": 5.8,
                      "iaa": 8.0, "ieg": 5.2, "ips": 5.5, "ida": 4.9, "ipv": 5.6, "ian": 5.0, "mat": 4.5,
                      "por": 5.3, "ing": None, "pedra_ord": 1.0, "pedra_anterior_ord": None,
                      "delta_inde_1y": -0.6, "escola_publica": 1.0},
            "output": {"probabilidade_risco": 0.7, "necessita_acompanhamento_adicional": True}}


def test_continuous_monitoring_insufficient_data(tmp_path):
    log = tmp_path / "log.jsonl"
    log.write_text("\n".join(json.dumps(_fake_event(i)) for i in range(3)), encoding="utf-8")
    out = continuous.run_continuous_monitoring(log_path=log, history_path=tmp_path / "h.jsonl")
    assert out["status"] == "DADOS_INSUFICIENTES"
    assert not (tmp_path / "h.jsonl").exists()


def test_continuous_monitoring_writes_history(tmp_path):
    log = tmp_path / "log.jsonl"
    log.write_text("\n".join(json.dumps(_fake_event(i)) for i in range(40)), encoding="utf-8")
    rng = np.random.default_rng(0)
    ref = pd.DataFrame(rng.normal(5, 1, size=(200, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    hist = tmp_path / "h.jsonl"
    out = continuous.run_continuous_monitoring(log_path=log, history_path=hist, reference_df=ref)
    assert out["status"] in {"OK", "RETREINAR"}
    assert out["records_in_window"] == 40
    assert len(continuous.read_history(hist)) == 1


def test_summarize_operations_reports_volume_and_latency():
    recs = [{"output": {"latency_ms": float(v)}} for v in range(1, 101)]
    ops = continuous.summarize_operations(recs)
    assert ops["volume"] == 100
    assert ops["latency_ms_p95"] >= ops["latency_ms_p50"]
    assert ops["latency_ms_max"] == 100.0


def test_summarize_operations_without_latency():
    assert continuous.summarize_operations([{"output": {}}])["latency_ms_p95"] is None
