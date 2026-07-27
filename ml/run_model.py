import numpy as np
import tensorflow as tf
import random
import joblib

from ml.data import (
    load_company_data, clean_data, time_based_split,
    scale_data, create_windows, FEATURE_COLUMNS, TARGET_COLUMNS
)

from ml.autoencoder import train_autoencoder
from ml.joint_model import train_joint_model

import matplotlib.pyplot as plt

if __name__ == "__main__":
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    df = load_company_data()
    df = clean_data(df)
    train_df, test_df = time_based_split(df)
    train_scaled, test_scaled, scaler = scale_data(train_df, test_df)

    # targets are just the high/low columns, sliced from the same scaled array
    target_idx = [FEATURE_COLUMNS.index(c) for c in TARGET_COLUMNS]
    X_train, y_train = create_windows(train_scaled, train_scaled[:, target_idx])
    X_test, y_test = create_windows(test_scaled, test_scaled[:, target_idx])

    print("X_train:", X_train.shape, "y_train:", y_train.shape)
    print("X_test:", X_test.shape, "y_test:", y_test.shape)

    joint_model, joint_history = train_joint_model(X_train, y_train, X_test, y_test)

    print("Final prediction loss (train):", joint_history.history["prediction_loss"][-1])
    print("Final prediction loss (val):  ", joint_history.history["val_prediction_loss"][-1])
    print("Final reconstruction loss (val):", joint_history.history["val_reconstruction_loss"][-1])

    val_pred_losses = joint_history.history["val_prediction_loss"]
    best_epoch = np.argmin(val_pred_losses)
    print(f"Best val_prediction_loss: {val_pred_losses[best_epoch]:.4f} at epoch {best_epoch+1}")
    print(f"Total epochs run: {len(val_pred_losses)}")

    joint_model.save("model/joint_autoencoder_lstm.keras")
    joblib.dump(scaler, "model/scaler.joblib")
    print("Model and scaler saved to model/")