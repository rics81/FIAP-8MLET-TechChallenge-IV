import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

from pandas.tseries.offsets import BDay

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
        dates.append(df.index[end - 1 + horizon])
    return dates


if __name__ == "__main__":
    # ---- load the saved model and scaler, rebuild just the most recent window(s) ----
    joint_model = load_model("model/joint_autoencoder_lstm.keras")
    scaler = joblib.load("model/scaler.joblib")

    test_df = load_company_data(limit=RECOVERY_DAYS)
    test_df = clean_data(test_df)
    test_scaled = scaler.transform(test_df[FEATURE_COLUMNS])

    target_idx = [FEATURE_COLUMNS.index(c) for c in TARGET_COLUMNS]
    X_test, y_test = create_windows(test_scaled, test_scaled[:, target_idx])

    # X_all (horizon=0) is a superset of X_test: a window's content only depends on
    # (start, lookback), never on horizon, so X_all's first len(X_test) windows are
    # exactly X_test, followed by the HORIZON trailing windows the horizon=HORIZON
    # call above drops (no real target exists for them yet - that's our forecast).
    X_all, _ = create_windows(test_scaled, test_scaled[:, target_idx], horizon=0)
    X_forecast = X_all[-HORIZON:]

    # single predict() call for both, returns [reconstruction, prediction]
    _, y_pred_scaled_all = joint_model.predict(X_all)
    y_pred_scaled = y_pred_scaled_all[:len(X_test)]
    y_forecast_scaled = y_pred_scaled_all[-HORIZON:]

    y_forecast_real = inverse_transform_columns(y_forecast_scaled, scaler, FEATURE_COLUMNS, TARGET_COLUMNS)

    forecast_window_end_dates = test_df.index[-HORIZON:]
    forecast_target_dates = [d + HORIZON * BDay() for d in forecast_window_end_dates]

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

    # forecast points: no ground truth exists yet, so mark them distinctly (dotted + dots)
    # instead of plotting on the same "Real"/"Predicted" lines.
    plt.plot(forecast_target_dates, y_forecast_real[:, 0], color="tab:green",
              linestyle=":", marker="o", label="Forecast high")
    plt.plot(forecast_target_dates, y_forecast_real[:, 1], color="tab:red",
              linestyle=":", marker="o", label="Forecast low")
    plt.fill_between(forecast_target_dates, y_forecast_real[:, 0] - band_high, y_forecast_real[:, 0] + band_high,
                    color="tab:green", alpha=0.15)
    plt.fill_between(forecast_target_dates, y_forecast_real[:, 1] - band_low, y_forecast_real[:, 1] + band_low,
                    color="tab:red", alpha=0.15)

    plt.legend()
    plt.show()

    print(f"Predicted high RMSE: {pred_rmse_real[0]:.2f}, low RMSE: {pred_rmse_real[1]:.2f}")
    for d, (hi, lo) in zip(forecast_target_dates, y_forecast_real):
        print(f"Forecast {d.date()}: high={hi:.2f}, low={lo:.2f}")