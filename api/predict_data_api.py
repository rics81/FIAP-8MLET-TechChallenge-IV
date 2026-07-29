"""
predict_data_api.py

REST API version of predict_data.py. Same math, same model, same scaler —
just exposed over HTTP instead of printed to stdout / plotted with matplotlib.

Three endpoints:

  GET  /health
      Liveness check.

  GET  /forecast/{company_id}
      Pulls the most recent rows for `company_id` from Supabase (same as
      predict_data.py), rebuilds the last windows, and returns the D+HORIZON
      high/low forecast plus a +/- RMSE confidence band.

  GET  /backtest/{company_id}?days=90
      Same as the "historical" half of predict_data.py's plot: real vs.
      predicted high/low over the most recent `days` of already-known data.
      Useful for a frontend chart, or for sanity-checking the deployed model.

  POST /predict
      Lets a caller supply their own historical rows (already containing the
      17 engineered feature columns — open/high/low/close/adj_close plus the
      technical indicators) instead of reading from the DB. Must include at
      least LOOKBACK + HORIZON rows, ordered oldest -> newest. Returns the
      same forecast shape as /forecast/{company_id}.

Run locally:
    uvicorn api.predict_data_api:app --reload --port 8000
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pandas.tseries.offsets import BDay
from pydantic import BaseModel, Field
from tensorflow.keras.models import load_model

from ml.data import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    LOOKBACK,
    HORIZON,
    load_company_data,
    clean_data,
    create_windows,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_PATH = MODEL_DIR / "joint_autoencoder_lstm.keras"
SCALER_PATH = MODEL_DIR / "scaler.joblib"

# same value predict_data.py hardcodes from the last training run — mean
# val_prediction_loss over both high/low, in scaled space.
VAL_PREDICTION_LOSS = 0.005412824917584658
CONFIDENCE_Z = 1.0  # 1-sigma band (~68%)

RECOVERY_DAYS = 90  # enough recent rows to build a few windows

# ---------------------------------------------------------------------------
# Model / scaler loaded once per container, reused across requests
# ---------------------------------------------------------------------------

_model = None
_scaler = None
_target_idx = [FEATURE_COLUMNS.index(c) for c in TARGET_COLUMNS]


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(f"Model file not found at {MODEL_PATH}")
        _model = load_model(MODEL_PATH)
    return _model


def get_scaler():
    global _scaler
    if _scaler is None:
        if not SCALER_PATH.exists():
            raise RuntimeError(f"Scaler file not found at {SCALER_PATH}")
        _scaler = joblib.load(SCALER_PATH)
    return _scaler


# ---------------------------------------------------------------------------
# Shared math (ported straight from predict_data.py)
# ---------------------------------------------------------------------------

def inverse_transform_columns(
    scaled_values: np.ndarray, scaler, feature_columns: list, columns: list
) -> np.ndarray:
    n = scaled_values.shape[0]
    dummy = np.zeros((n, len(feature_columns)))
    col_idx = [feature_columns.index(c) for c in columns]
    dummy[:, col_idx] = scaled_values
    inverted = scaler.inverse_transform(dummy)
    return inverted[:, col_idx]


def get_window_target_dates(df: pd.DataFrame, lookback: int, horizon: int) -> list:
    dates = []
    last_start = len(df) - lookback - horizon
    for start in range(0, last_start + 1):
        end = start + lookback
        dates.append(df.index[end - 1 + horizon])
    return dates


def rmse_band():
    """Real-price +/- band derived from the trained model's val_prediction_loss."""
    scaler = get_scaler()
    pred_rmse_scaled = np.sqrt(VAL_PREDICTION_LOSS)
    target_scale = scaler.scale_[_target_idx]
    pred_rmse_real = pred_rmse_scaled / target_scale
    return CONFIDENCE_Z * pred_rmse_real  # [band_high, band_low]


def forecast_from_dataframe(df: pd.DataFrame) -> dict:
    """
    df: cleaned dataframe indexed by date, containing FEATURE_COLUMNS,
    with at least LOOKBACK + HORIZON rows, sorted ascending by date.

    Returns the D+HORIZON forecast for the trailing window(s), mirroring
    the "forecast" section of predict_data.py.
    """
    if len(df) < LOOKBACK + HORIZON:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Need at least {LOOKBACK + HORIZON} rows after cleaning, "
                f"got {len(df)}."
            ),
        )

    model = get_model()
    scaler = get_scaler()

    scaled = scaler.transform(df[FEATURE_COLUMNS])

    # horizon=0 windows are a superset: the last HORIZON of them have no
    # ground-truth target yet — those are exactly our forecast windows.
    X_all, _ = create_windows(scaled, scaled[:, _target_idx], horizon=0)
    X_forecast = X_all[-HORIZON:]

    _, y_pred_scaled_all = model.predict(X_forecast, verbose=0)
    y_forecast_real = inverse_transform_columns(
        y_pred_scaled_all, scaler, FEATURE_COLUMNS, TARGET_COLUMNS
    )

    forecast_window_end_dates = df.index[-HORIZON:]
    forecast_target_dates = [d + HORIZON * BDay() for d in forecast_window_end_dates]

    band_high, band_low = rmse_band()

    forecast = []
    for d, (hi, lo) in zip(forecast_target_dates, y_forecast_real):
        forecast.append(
            {
                "date": d.strftime("%Y-%m-%d"),
                "high": round(float(hi), 2),
                "low": round(float(lo), 2),
                "high_band": round(float(band_high), 2),
                "low_band": round(float(band_low), 2),
            }
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "lookback": LOOKBACK,
        "horizon": HORIZON,
        "last_known_date": df.index[-1].strftime("%Y-%m-%d"),
        "forecast": forecast,
    }


def backtest_from_dataframe(df: pd.DataFrame) -> dict:
    """Real vs. predicted high/low for already-known target days (test slice)."""
    if len(df) < LOOKBACK + HORIZON + 1:
        raise HTTPException(
            status_code=400,
            detail=f"Need at least {LOOKBACK + HORIZON + 1} rows after cleaning.",
        )

    model = get_model()
    scaler = get_scaler()

    scaled = scaler.transform(df[FEATURE_COLUMNS])
    X, y = create_windows(scaled, scaled[:, _target_idx])

    _, y_pred_scaled = model.predict(X, verbose=0)
    y_pred_real = inverse_transform_columns(y_pred_scaled, scaler, FEATURE_COLUMNS, TARGET_COLUMNS)
    y_real = inverse_transform_columns(y, scaler, FEATURE_COLUMNS, TARGET_COLUMNS)

    close_idx = FEATURE_COLUMNS.index("close")
    close_targets_scaled = np.array(
        [
            scaled[end - 1 + HORIZON, close_idx]
            for end in range(LOOKBACK, len(scaled) - HORIZON + 1)
        ]
    )
    close_real = inverse_transform_columns(
        close_targets_scaled.reshape(-1, 1), scaler, FEATURE_COLUMNS, ["close"]
    )

    dates = get_window_target_dates(df, LOOKBACK, HORIZON)

    points = []
    for d, real, pred, close in zip(dates, y_real, y_pred_real, close_real):
        points.append(
            {
                "date": d.strftime("%Y-%m-%d"),
                "real_high": round(float(real[0]), 2),
                "pred_high": round(float(pred[0]), 2),
                "real_low": round(float(real[1]), 2),
                "pred_low": round(float(pred[1]), 2),
                "close": round(float(close[0]), 2),
            }
        )

    band_high, band_low = rmse_band()
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rmse_high": round(float(band_high), 2),
        "rmse_low": round(float(band_low), 2),
        "points": points,
    }


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class PriceRow(BaseModel):
    date: str
    open: float
    high: float
    low: float
    close: float
    adj_close: float
    rsi_14: float
    mfi_14: float
    ema_9: float
    ema_21: float
    ema_200: float
    macd_line: float
    macd_signal: float
    macd_hist: float
    bb_upper: float
    bb_middle: float
    bb_lower: float
    atr_14: float


class PredictRequest(BaseModel):
    rows: List[PriceRow] = Field(
        ...,
        description=(
            f"Historical rows, oldest first, at least LOOKBACK+HORIZON "
            f"({LOOKBACK + HORIZON}) of them, already containing the 17 "
            f"engineered feature columns the model was trained on."
        ),
    )


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Stock High/Low Forecast API",
    description="Serves the joint autoencoder+LSTM model trained for the Fase 4 Tech Challenge.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    try:
        get_model()
        get_scaler()
        return {"status": "ok"}
    except Exception as exc:  # model/scaler missing or failed to load
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/forecast/{company_id}")
def forecast(company_id: int):
    df = load_company_data(company_id=company_id, limit=RECOVERY_DAYS)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No data for company_id={company_id}")
    df = clean_data(df)
    result = forecast_from_dataframe(df)
    result["company_id"] = company_id
    return result


@app.get("/backtest/{company_id}")
def backtest(company_id: int, days: int = RECOVERY_DAYS):
    df = load_company_data(company_id=company_id, limit=days)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No data for company_id={company_id}")
    df = clean_data(df)
    result = backtest_from_dataframe(df)
    result["company_id"] = company_id
    return result


@app.post("/predict")
def predict(request: PredictRequest):
    rows = [r.model_dump() for r in request.rows]
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing feature columns: {missing}")

    df = df.dropna(subset=FEATURE_COLUMNS)
    return forecast_from_dataframe(df)