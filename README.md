# Passos Mágicos — Pipeline MLOps Longitudinal (PEDE 2022–2025)

Pipeline de Machine Learning e engenharia MLOps aplicado aos dados longitudinais da **Associação Passos Mágicos (PEDE, 2022–2025)**, estruturado com **anti-leakage** estrito ($t \rightarrow t+1$), validação *out-of-time* (OOT), explicabilidade local (**SHAP**), diagnóstico de **calibração probabilística** (*Brier Score*, *Isotonic* & *Platt Scaling*), teste estatístico não paramétrico **KS**, **MLflow Registry**, **Quality Gate**, **FastAPI**, **Streamlit** (4 abas) e monitoramento de **drift** via **PSI**.

## A História por Trás do Pipeline

Na Associação Passos Mágicos, agir cedo faz toda a diferença na trajetória de crianças e jovens em situação de vulnerabilidade. Quando um estudante começa a perder tração no ciclo $t$, esperar o problema se consolidar no ciclo seguinte ($t+1$) torna o acompanhamento mais difícil — mas sair apontando "rótulos" automáticos sem contexto seria pedagógica e eticamente inadequado.

Por isso, este projeto foi desenhado como um **radar preventivo com apoio *Human-in-the-Loop***: o modelo estima sinais prospectivos ($t \rightarrow t+1$) para ajudar a equipe multidisciplinar a priorizar quem pode precisar de atenção adicional, mantendo sempre a decisão final com quem acompanha o estudante de perto.

Ao longo da construção, cada camada técnica respondeu a um desafio concreto dos dados longitudinais:

1. **Respeitar o tempo sem vazar o futuro:** os splits cronológicos (`2022→2023`, `2023→2024` e teste OOT `2024→2025`) e as 23 features garantem que o treino não "espie" o futuro nem estatísticas globais.
2. **Priorizar quem não pode ficar para trás:** como deixar de apoiar um estudante em risco tem custo assimétrico, o *Quality Gate* avalia *PR-AUC*, *ROC-AUC* e *Recall* com limiar calibrado via *F2-Score* (`0.38`) frente ao *baseline* heurístico.
3. **Explicar cada caso e auditar a confiança das probabilidades:** o módulo SHAP local (`xai_local.py`) mostra o que puxa o risco para cima ou para baixo em uma simulação específica, enquanto `calibration_diag.py` compara probabilidade bruta, *Isotonic* e *Platt scaling* (*Brier Score* e *Reliability Diagram*) fora da amostra.
4. **Enxergar quando o mundo muda:** quando a reestruturação metodológica de 2025 altera a distribuição das variáveis (*domain shift*), o monitoramento de *drift* (**PSI** e **KS**) sinaliza a mudança de forma contínua (janela móvel sobre o log de inferências e histórico de auditorias), para que a equipe decida sobre o retreinamento em vez de deixar o modelo operar "no escuro".

---

## 1. Hipótese Científica e Desenho Anti-Leakage

- **Objetivo:** Estimar no ciclo $t$ a necessidade de acompanhamento educacional/psicopedagógico no ciclo subsequente ($t+1$), apoiando a atuação preventiva da equipe multidisciplinar com abordagem *Human-in-the-Loop*.
- **Prevenção de Data Leakage ($t \rightarrow t+1$):** Divisão cronológica estrita (*out-of-time*: treino `2022→2023`, validação `2023→2024`, teste OOT `2024→2025`), impedindo que informações futuras ou transformações ajustadas em toda a série temporal contaminem treino ou avaliação.
- **Reestruturação PEDE 2025 e Inferência Estatística:** Mudanças metodológicas entre ciclos geram *domain shift* e ausência não aleatória (*MAR/MNAR*). O pipeline audita mudanças usando estatística descritiva, teste de Kolmogorov-Smirnov (`ks_2samp`) e *Population Stability Index* (**PSI**).

---

## Trajetória Analítica até a Fase 5

A construção desta solução apoia-se na evolução progressiva ao longo das fases do programa, unindo rigor analítico, modelagem, aprendizagem profunda/NLP e engenharia de MLOps:

- **Fase 1 — Estruturação analítica e risco com CRISP-DM:** base metodológica de entendimento do problema, preparação de dados e modelagem de risco (`payflow-risk-model-crispdm`) com foco em validação e disciplina analítica.
- **Fase 2 — Pipelines e dados educacionais:** amadurecimento de fluxos de processamento e avaliação em contexto educacional (`pipeline-hibrido-alfabetizacao-brasil`).
- **Fase 3 — Machine Learning e MLOps:** consolidação de práticas de treino, avaliação, registo e operacionalização de modelos.
- **Fase 4 — Deep Learning and NLP:** aprofundamento em arquiteturas neurais e processamento de linguagem natural, ampliando a leitura de sinais complexos e não lineares.
- **Fase 5 — MLOps Longitudinal na Passos Mágicos (PEDE 2022–2025):** aplicação de desenho *anti-leakage* ($t \rightarrow t+1$), validação *out-of-time*, explicabilidade local por estudante (**SHAP**), calibração probabilística (*Isotonic Regression* e *Platt Scaling* com *Reliability Diagram*), análise de *drift* (KS e PSI), governação com *MLflow Registry* e *Quality Gate*, serviço em *FastAPI*, visualização interativa de 4 abas em *Streamlit* (*Human-in-the-Loop*) e automação de qualidade (**19 testes automatizados**).

---

## 2. Estrutura do Repositório

- `.github/workflows/`: integração contínua (`flake8` lint e testes automatizados) e auditoria semanal de *drift* (`drift-monitor.yml`).
- `artifacts/`: modelo campeão (`champion_model.joblib` — `candidate_random_forest` v1.0.0, limiar F2 `0.38`), relatórios de *quality gate* e *drift*, e trilha de auditoria JSONL.
- `data/raw/`, `data/processed/`, `data/reference/`: base bruta, splits temporais em Parquet (`train_2022_2023`, `val_2023_2024`, `test_2024_2025`) e base de referência para *drift*.
- `docs/`: *Architecture*, *Data Card*, *Model Card* e *Monitoring Plan*.
- `src/serving/`: inferência compartilhada (`inference.py`: carregamento do modelo campeão e montagem das features), reaproveitada por API, Streamlit, testes e monitoramento.
- `notebooks/`: cadernos `01`, `02` e `03` (EDA/qualidade, features/experimentos e registry/quality gate/serving).
- `src/api/`: API REST tipada em FastAPI (`/health`, `/predict`, `/monitoring/drift`) com contratos Pydantic e auditoria de inferências.
- `src/app/`: interface interativa em Streamlit (`streamlit_app.py`), módulo de explicabilidade local (`xai_local.py`) e diagnóstico de calibração (`calibration_diag.py`).
- `src/monitoring/` & `src/pipeline/`: detector de *drift* (`drift_detector.py`), monitoramento contínuo (`continuous.py`) e pipeline ML (`data_validation.py`, `features.py`, `train.py`, `evaluate.py`, `oot_analysis.py`, `register.py`).
- `tests/`: suíte de **19 testes automatizados** com `Pytest` (`test_features.py`, `test_input_validation.py`, `test_model_quality_gate.py`, `test_xai_and_calibration.py`, `test_oot_and_monitoring.py`).

---

## Arquitetura da Solução

O pipeline vai do dado bruto até a decisão humana, passando por um Quality Gate antes do registro do modelo:

![Arquitetura da solução](docs/arquitetura.png)

Versão em texto do mesmo fluxo:

```
        [ Base PEDE (Excel, ciclos 2022-2025) ]
                         |
                         v
        [ Validação de Entrada: data_validation.py ]
                         |
                         v
   [ Features Longitudinais: ciclo t -> risco em t+1 ]
      23 variáveis (sem genero_bin) | Split temporal
                         |
                         v
   [ Treino e Seleção do Campeão: Random Forest ]
            Rastreamento no MLflow
                         |
                         v
   [ Quality Gate: métricas, calibração e XAI ]
                         |
            reprovado    |    aprovado
         (não registra)  v
   [ Registro: Unity Catalog (Databricks), versão 3 ]
                         |
         +---------------+----------------+
         v                                v
 [ Model Serving: Databricks ]    [ API FastAPI (Docker) ]
                                           |
                    +----------------------+----------------+
                    v                                       v
     [ Dashboard Streamlit + XAI local ]     [ Log de Auditoria (JSONL) ]
                    |                                       |
                    |                                       v
                    |                   [ Auditoria de Drift: PSI + KS ]
                    |                       (janela móvel + histórico, vs. referência)
                    |                                       |
                    +-------------------+-------------------+
                                        v
               [ Revisão Humana: Equipe Pedagógica decide ]
```

---

## 3. Como Executar Localmente

### Ambiente, Lint e Suíte de 19 Testes

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
flake8 src tests --max-line-length=120 --ignore=E501,W503,E402
PYTHONPATH=. pytest -v tests/
```

## Deploy na Databricks

O modelo foi treinado, registrado e publicado na Databricks Free Edition:

- **Treino:** pipeline do projeto executado em notebook, com rastreamento no MLflow.
- **Registro:** Unity Catalog, `workspace.default.passos_magicos_risk_classifier`, versão 3.
- **Modelo:** Random Forest com 23 variáveis, sem `genero_bin`, aprovado no Quality Gate.
- **Serving:** endpoint `passos-magicos-risk-classifier` (CPU 4 GB, scale to zero).
- **URL:** https://dbc-6beb4054-21cf.cloud.databricks.com/serving-endpoints/passos-magicos-risk-classifier/invocations
- **Teste:** 3 registros de validação, resposta `[0, 0, 1]`.

O endpoint exige autenticação e retorna a classe com o corte padrão de 0,5, e não o limiar de 0,38 definido no projeto.


### Evidências

![Endpoint na versão 3](docs/evidencias/01-endpoint-versao3.png)
![Teste do endpoint](docs/evidencias/02-teste-endpoint.png)
![Versões do modelo](docs/evidencias/03-versoes-modelo.png)
![Modelo com 23 variáveis](docs/evidencias/04-modelo-23-variaveis.png)

## 4. Atualização pós-feedback da avaliação

- **Queda Validação → OOT:** investigada em [`docs/analise_oot.md`](docs/analise_oot.md) (`python -m src.pipeline.oot_analysis`). O Quality Gate agora registra `oot_degradation` com tolerâncias configuráveis.
- **Modularização:** `train.py` dividido em `fit_and_evaluate`, `select_champion`, `build_gate_report` e `save_champion_bundle`; inferência compartilhada (API, Streamlit, testes e monitoramento) em `src/serving/inference.py`.
- **Monitoramento contínuo:** `src/monitoring/continuous.py` audita uma janela móvel do log de inferências contra a base de referência e acumula `artifacts/drift_history.jsonl`. Disponível via `GET /monitoring/drift`, via `python -m src.monitoring.continuous` e agendado semanalmente em `.github/workflows/drift-monitor.yml`.
