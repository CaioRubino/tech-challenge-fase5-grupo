# Análise da queda de desempenho: Validação (2023→2024) vs. Teste OOT (2024→2025)

Reprodução: `PYTHONPATH=. python -m src.pipeline.oot_analysis` (gera `artifacts/oot_analysis_report.json`).

## Resultado observado (Random Forest campeão, limiar F2 = 0,38)

| Métrica | Validação | OOT | Queda |
|---|---|---|---|
| PR-AUC | 0,499 | 0,230 | 0,270 |
| ROC-AUC | 0,819 | 0,548 | 0,270 |
| Recall | 0,783 | 0,454 | 0,330 |
| Brier | 0,134 | 0,237 | +0,104 |

Fonte: `artifacts/quality_gate_report.json` (modelo campeão oficial). Os experimentos abaixo são reproduzidos por `src/pipeline/oot_analysis.py` com a mesma semente; podem diferir na 3ª casa decimal conforme a versão das bibliotecas.

Taxa de positivos: treino 20,7%, validação 17,7%, OOT 20,0%. A prevalência é estável, portanto a queda **não** vem de mudança no desbalanceamento.

## Hipóteses testadas

1. **Falta de dados recentes?** Retreino com 2022→2024 (treino + validação) e teste no mesmo OOT: ROC-AUC 0,551, PR-AUC 0,222. Não melhora. Mais dados históricos não resolvem.
2. **Limiar mal escolhido?** Com limiar ótimo do próprio retreino (0,35) o F2 no OOT fica em 0,38. O limiar não explica a queda.
3. **O problema é do modelo ou do alvo?** O baseline heurístico (regra INDE/Pedra) também cai no OOT (ROC-AUC 0,533, PR-AUC 0,224), ficando no mesmo nível do modelo em PR-AUC e ROC-AUC. Em 2025 as features disponíveis passaram a ter pouco poder preditivo sobre o alvo.
4. **Domain shift?** O PSI treino→OOT das features mais importantes é moderado (`inde` 0,16; `ieg` 0,22; `mat` 0,23; `media_psico` 0,20). Coerente com a reestruturação metodológica do PEDE 2025, que também altera a relação entre indicadores e risco (concept drift), não só a distribuição.
5. **Viés otimista da validação.** Campeão e limiar são escolhidos na própria validação, então o desempenho de 2023→2024 é um limite superior.

## Conclusão e ação

O modelo atual **não deve ser usado como classificador autônomo** para 2025. Serve apenas como sinal auxiliar sob revisão humana (Human-in-the-Loop), com PR-AUC e ROC-AUC próximos aos da regra heurística no OOT. O Quality Gate agora inclui a seção `oot_degradation` (tolerâncias em `src/config.py`: `MAX_OOT_PR_AUC_DROP`, `MAX_OOT_ROC_AUC_DROP`, `MAX_OOT_RECALL_DROP`), que sinaliza `ALERTA_DEGRADACAO_OOT` sem bloquear o registro, e o monitoramento contínuo passa a acompanhar o drift em produção.

Próximos passos sugeridos: rotular os dados de 2025 e reavaliar a definição do alvo sob a nova metodologia; validação temporal em janelas deslizantes; recalibração com dados de 2025.
