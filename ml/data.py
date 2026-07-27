import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from data_pipeline.supabase_client import get_client

COMPANY_ID = 145

FEATURE_COLUMNS = [
    "open", "high", "low", "close", "adj_close",
    "rsi_14", "mfi_14",
    "ema_9", "ema_21", "ema_200",
    "macd_line", "macd_signal", "macd_hist",
    "bb_upper", "bb_middle", "bb_lower", "atr_14"
]
TARGET_COLUMNS = ["high", "low"]
LOOKBACK = 20   # trading days of history per window
HORIZON = 3     # predict D+3


# ---- Step 1: load raw data ----
def load_company_data(company_id: int = COMPANY_ID, limit: int | None = None) -> pd.DataFrame:
    """Pull stock_prices rows for a company, sorted by date ascending.

    limit: if set, fetch only the most recent `limit` rows instead of the full history.
    """
    client = get_client()
    query = (
        client.table("stock_prices")
        .select("date, " + ", ".join(FEATURE_COLUMNS))
        .eq("company_id", company_id)
    )
    if limit is not None:
        rows = query.order("date", desc=True).limit(limit).execute().data
        rows = list(reversed(rows))
    else:
        rows = query.order("date", desc=False).execute().data

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    return df


# ---- Step 2: drop warm-up NaNs ----
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows before indicators are fully warmed up (ema_200 needs ~200 rows)."""
    before = len(df)
    df = df.dropna(subset=FEATURE_COLUMNS)
    print(f"Dropped {before - len(df)} warm-up rows (of {before}); {len(df)} remain.")
    return df


# ---- Step 3: time-based train/test split (done on the RAW cleaned df, before scaling/windowing) ----
def time_based_split(df: pd.DataFrame, test_frac: float = 0.15):
    """Split chronologically: first (1 - test_frac) rows = train, rest = test."""
    cutoff = int(len(df) * (1 - test_frac))
    train_df = df.iloc[:cutoff]
    test_df = df.iloc[cutoff:]
    print(f"Train: {len(train_df)} rows ({train_df.index.min()} to {train_df.index.max()})")
    print(f"Test:  {len(test_df)} rows ({test_df.index.min()} to {test_df.index.max()})")
    return train_df, test_df


# ---- Step 4: fit scaler on TRAIN ONLY, apply to both ----
def scale_data(train_df: pd.DataFrame, test_df: pd.DataFrame):
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_df[FEATURE_COLUMNS])
    test_scaled = scaler.transform(test_df[FEATURE_COLUMNS])
    return train_scaled, test_scaled, scaler


# ---- Step 5: windowing (stride = 1), applied separately to train and test ----
def create_windows(features: np.ndarray, targets: np.ndarray, lookback: int = LOOKBACK, horizon: int = HORIZON):
    """
    Slide a window of `lookback` days across `features`, pairing each window
    with the target `horizon` days after the window's last day.
    """
    X, y = [], []
    last_start = len(features) - lookback - horizon

    for start in range(0, last_start + 1):
        end = start + lookback
        target_idx = end - 1 + horizon
        X.append(features[start:end])
        y.append(targets[target_idx])

    return np.array(X), np.array(y)