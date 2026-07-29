# ITSA4 Stock Price Predictor (LSTM)

Tech Challenge - Fase 04 - Pós Tech Machine Learning Engineering

Pipeline de dados ponta a ponta para prever os preços de máxima e mínima (D+3) da ação **ITSA4**, usando um modelo conjunto autoencoder + LSTM, com dados históricos armazenados no Supabase e uma API de inferência publicada no Modal.

## Arquitetura

```
investidor10 (scrap)        yfinance (histórico OHLCV)
        │                            │
        ▼                            ▼
data_pipeline/scrap_tickers.py   data_pipeline/load_ticker_hist_data.py
        │                            │
        └──────────► Supabase (Postgres) ◄──────────┘
                          │
                          ▼
                    ml/data.py (limpeza, indicadores técnicos, janelas)
                          │
                          ▼
              ml/run_model.py (treino autoencoder + LSTM conjunto)
                          │
                          ▼
              model/joint_autoencoder_lstm.keras
              model/scaler.joblib
                          │
                          ▼
              api/predict_data_api.py (FastAPI: /forecast, /backtest, /predict)
                          │
                          ▼
              modal_app/modal_app.py (deploy como endpoint público no Modal)
```

- **data_pipeline/**: raspagem dos tickers da B3 (investidor10), sincronização da tabela `companies` e carga/atualização do histórico de preços (yfinance) e indicadores técnicos no Supabase.
- **ml/**: preparação dos dados (janelas de `LOOKBACK=20` dias para prever `HORIZON=3` dias à frente), definição e treino do modelo (autoencoder para reconstrução + LSTM para previsão de high/low) e script de avaliação (`predict_data.py`, com gráficos).
- **model/**: artefatos treinados (`joint_autoencoder_lstm.keras`, `scaler.joblib`) usados tanto localmente quanto pela API.
- **api/**: API REST (FastAPI) que carrega o modelo treinado e expõe previsão, backtest e um endpoint que aceita dados históricos arbitrários.
- **modal_app/**: empacota a API acima como uma função serverless no [Modal](https://modal.com), com o modelo e o código embutidos na imagem.

## Setup

1. Crie o ambiente e instale as dependências:
   ```bash
   conda create -n tc4 python=3.12
   conda activate tc4
   pip install -r requirements.txt
   ```

2. Configure as credenciais do Supabase copiando `.env.example` para `.env`:
   ```bash
   cp .env.example .env
   ```
   Preencha `SUPABASE_URL` e `SUPABASE_KEY` (chave `service_role`, não a `anon` — o pipeline grava em tabelas com RLS habilitado).

3. (Opcional) Popule o banco:
   ```bash
   python -m data_pipeline.sync_companies        # sincroniza a tabela companies
   python -m data_pipeline.load_ticker_hist_data  # baixa histórico + indicadores do yfinance
   ```

4. Treine o modelo (gera os artefatos em `model/`):
   ```bash
   python -m ml.run_model
   ```

5. Rode a API localmente:
   ```bash
   uvicorn api.predict_data_api:app --reload --port 8000
   ```
   Endpoints principais: `GET /health`, `GET /forecast/{company_id}`, `GET /backtest/{company_id}?days=90`, `POST /predict`.

6. Deploy no Modal (produção):
   ```bash
   modal setup  # autenticação, uma vez
   modal secret create supabase-secret SUPABASE_URL=... SUPABASE_KEY=...
   modal deploy modal_app/modal_app.py
   ```
   Para desenvolvimento com hot-reload: `modal serve modal_app/modal_app.py`.

## Estrutura do projeto

```
api/                     API FastAPI de inferência (health, forecast, backtest, predict)
data_pipeline/           Scrap de tickers da B3, sincronização e carga de histórico no Supabase
ml/
  data.py                Carregamento, limpeza e janelamento dos dados (LOOKBACK/HORIZON)
  joint_model.py          Modelo conjunto: encoder compartilhado com cabeça de reconstrução
                          (autoencoder) e cabeça LSTM de previsão (high/low)
  run_model.py            Script de treino ponta a ponta, salva os artefatos em model/
  predict_data.py         Avaliação/plot local (real vs. previsto)
model/                    Artefatos treinados (modelo .keras + scaler .joblib)
modal_app/                Deploy da API como função serverless no Modal
requirements.txt          Dependências do projeto
.env.example              Template de variáveis de ambiente (Supabase)
```
