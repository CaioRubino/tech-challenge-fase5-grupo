# Plano de Monitoramento e Observabilidade (PSI & Auditoria)

## Métricas de Estabilidade
* **Population Stability Index (PSI)**: monitora a mudança de distribuição entre a população de referência e janelas subsequentes (`< 0.10` estável; `0.10` a `< 0.25` drift moderado/investigar; `>= 0.25` drift severo/avaliar retreinamento).
* **Estatística Kolmogorov-Smirnov (KS)**: complementa a detecção de deslocamento contínuo nas distribuições.

## Eventos de Reestruturação e Ação Operacional
* Na transição envolvendo 2024–2025, alterações metodológicas (como reestruturação de fases e metodologia Casa Mágica / PEDE 2025) geram drift severo em features específicas, acionando o gatilho de investigação e eventual retreinamento.
* Registros de inferência são auditados para rastreabilidade operacional.

## Observabilidade Operacional (API e Pipeline)
* **Volume e latencia:** cada inferencia grava `latency_ms` no log de auditoria (`artifacts/inference_audit_log.jsonl`). O monitoramento continuo resume a janela movel com volume e latencia p50/p95/max (`operations` em `artifacts/drift_history.jsonl`).
* **Falhas:** a API responde `503` quando o artefato do modelo nao existe e `422` para entradas fora do contrato Pydantic; linhas corrompidas do log sao ignoradas e janelas com poucos registros retornam `DADOS_INSUFICIENTES` (com `warning` no log).
* **Alertas:** o workflow semanal `.github/workflows/drift-monitor.yml` roda `python -m src.monitoring.continuous --fail-on-retrain`. Com status `RETREINAR` (drift severo) o job falha e o GitHub notifica a equipe por e-mail; a degradacao Validacao -> OOT aparece em `oot_degradation` no Quality Gate.
* **Consulta sob demanda:** `GET /monitoring/drift` executa a mesma auditoria e acrescenta o resultado ao historico.
* **Limites conhecidos:** sem coleta de metricas em tempo real (Prometheus/Grafana) e sem rotulos de producao para medir desempenho real; em ambiente produtivo, ambos seriam o proximo passo.
