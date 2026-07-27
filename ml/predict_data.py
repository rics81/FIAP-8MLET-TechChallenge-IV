import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

from ml.data import (
    load_company_data, clean_data, create_windows,
    FEATURE_COLUMNS, TARGET_COLUMNS, LOOKBACK, HORIZON
)

RECOVERY_DAYS = 90  # only need enough recent rows to build a few windows, not the full dataset

# val_prediction_loss from the last training run (mean over both high/low, in scaled [0,1]-ish space).
# Only this one applies here: reconstruction loss scores the autoencoder head, not the high/low prediction.
VAL_PREDICTION_LOSS = 0.005412824917584658
CONFIDENCE_Z = 1.0  # 1-sigma band (~68%), assuming ~normally distributed residuals

def inverse_transform_columns(scaled_values: np.ndarray, scaler, feature_columns: list, columns: list) -> np.ndarray:
    """
    Inverse-transform a subset of columns from scaled space back to real units.

    scaled_values: shape (n, len(columns)) - values in scaled [0,1]-ish space
    feature_columns: the full list the scaler was originally fit on
    columns: which of those columns `scaled_values` actually contains, in order

    Returns: shape (n, len(columns)) in real units (e.g. R$)
    """
    n = scaled_values.shape[0]
    dummy = np.zeros((n, len(feature_columns)))   # placeholder for all 17 columns
    col_idx = [feature_columns.index(c) for c in columns]
    dummy[:, col_idx] = scaled_values              # drop our real values into their correct slots
    inverted = scaler.inverse_transform(dummy)      # undo scaling across all 17 (only our slots matter)
    return inverted[:, col_idx]                     # pull just our columns back out

def get_window_target_dates(df, lookback: int, horizon: int) -> list:
    """Returns the target date for each window, in the same order create_windows produces them."""
    dates = []
    last_start = len(df) - lookback - horizon
    for start in range(0, last_start + 1):
        end = start + lookback
        target_idx = end - 1 + horizon
        dates.append(df.index[target_idx])
    return dates


def build_future_windows(features: np.ndarray, lookback: int, horizon: int) -> np.ndarray:
    """Windows whose target lands beyond the last available row, i.e. genuine future forecasts."""
    n = len(features)
    first_end = n - horizon + 1
    return np.array([features[end - lookback:end] for end in range(first_end, first_end + horizon)])

if __name__ == "__main__":
    # ---- load the saved model and scaler, rebuild just the most recent window(s) ----
    joint_model = load_model("model/joint_autoencoder_lstm.keras")
    scaler = joblib.load("model/scaler.joblib")

    test_df = load_company_data(limit=RECOVERY_DAYS)
    test_df = clean_data(test_df)
    test_scaled = scaler.transform(test_df[FEATURE_COLUMNS])

    target_idx = [FEATURE_COLUMNS.index(c) for c in TARGET_COLUMNS]
    X_test, y_test = create_windows(test_scaled, test_scaled[:, target_idx])

    # get predictions on the test set (returns [reconstruction, prediction])
    _, y_pred_scaled = joint_model.predict(X_test)

    # inverse-transform predicted and real high/low
    y_pred_real = inverse_transform_columns(y_pred_scaled, scaler, FEATURE_COLUMNS, TARGET_COLUMNS)
    y_test_real = inverse_transform_columns(y_test, scaler, FEATURE_COLUMNS, TARGET_COLUMNS)

    # also pull the real "close" price for the same target days, for context on the plot
    close_idx = FEATURE_COLUMNS.index("close")
    close_scaled = test_scaled[:, [close_idx]]  # full test_scaled array, close column only
    # align close values to each window's target day (same target_idx logic as create_windows)
    close_targets_scaled = np.array([
        test_scaled[end - 1 + HORIZON, close_idx]
        for end in range(LOOKBACK, len(test_scaled) - HORIZON + 1)
    ])
    close_targets_real = inverse_transform_columns(
        close_targets_scaled.reshape(-1, 1), scaler, FEATURE_COLUMNS, ["close"]
    )

    dates = get_window_target_dates(test_df, LOOKBACK, HORIZON)

    # ---- turn the scaled val_prediction_loss into a real-price error band per target column ----
    # MinMaxScaler: scaled = raw * scale_ + min_, so a delta in scaled space maps back via / scale_.
    pred_rmse_scaled = np.sqrt(VAL_PREDICTION_LOSS)
    target_scale = scaler.scale_[target_idx]  # [high_scale, low_scale]
    pred_rmse_real = pred_rmse_scaled / target_scale
    band_high, band_low = CONFIDENCE_Z * pred_rmse_real

    # ---- forecast the next HORIZON trading days beyond the last available row (no ground truth yet) ----

    X_future = build_future_windows(test_scaled, LOOKBACK, HORIZON)
    _, y_future_pred_scaled = joint_model.predict(X_future)
    y_future_pred_real = inverse_transform_columns(y_future_pred_scaled, scaler, FEATURE_COLUMNS, TARGET_COLUMNS)

    last_date = test_df.index[-1]
    future_dates = pd.bdate_range(last_date + pd.Timedelta(days=1), periods=HORIZON)
    print(f"Forecast for {future_dates[0].date()} to {future_dates[-1].date()} (beyond last known day {last_date.date()}):")
    for d, (hi, lo) in zip(future_dates, y_future_pred_real):
        print(f"  {d.date()}: high={hi:.2f}  low={lo:.2f}")

    plt.figure(figsize=(14, 6))
    plt.plot(dates, y_test_real[:, 0], label="Real high", color="tab:green")
    plt.plot(dates, y_pred_real[:, 0], label="Predicted high", color="tab:green", linestyle="--")
    plt.plot(dates, y_test_real[:, 1], label="Real low", color="tab:red")
    plt.plot(dates, y_pred_real[:, 1], label="Predicted low", color="tab:red", linestyle="--")
    plt.plot(dates, close_targets_real[:, 0], label="Close", color="tab:blue", alpha=0.6)

    # error cloud around the historical predictions, sized from the trained model's val_prediction_loss
    plt.fill_between(dates, y_pred_real[:, 0] - band_high, y_pred_real[:, 0] + band_high,
                    color="tab:green", alpha=0.15, label=f"±{CONFIDENCE_Z:.2g}·RMSE")
    plt.fill_between(dates, y_pred_real[:, 1] - band_low, y_pred_real[:, 1] + band_low,
                    color="tab:red", alpha=0.15)

    # connect the last predicted point to the future forecast so the dotted segment reads as a continuation
    forecast_dates = [dates[-1]] + list(future_dates)
    forecast_high = np.array([y_pred_real[-1, 0]] + list(y_future_pred_real[:, 0]))
    forecast_low = np.array([y_pred_real[-1, 1]] + list(y_future_pred_real[:, 1]))
    plt.plot(forecast_dates, forecast_high, label="Forecast high", color="tab:green", linestyle=":", marker="o")
    plt.plot(forecast_dates, forecast_low, label="Forecast low", color="tab:red", linestyle=":", marker="o")
    plt.fill_between(forecast_dates, forecast_high - band_high, forecast_high + band_high, color="tab:green", alpha=0.15)
    plt.fill_between(forecast_dates, forecast_low - band_low, forecast_low + band_low, color="tab:red", alpha=0.15)
    plt.axvline(last_date, color="gray", linestyle="--", alpha=0.5, label="Last known data")

    plt.xlabel("Date")
    plt.ylabel("Price (R$)")
    plt.title("ITSA4 — Predicted vs Real High/Low (D+3), with Close for reference")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("ml/prediction_vs_real.png")
    plt.show()