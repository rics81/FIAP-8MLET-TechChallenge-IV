import numpy as np
import tensorflow as tf
import random

from ml.data import (
    load_company_data, clean_data, time_based_split,
    scale_data, create_windows, FEATURE_COLUMNS, TARGET_COLUMNS
)

from ml.autoencoder import train_autoencoder
import matplotlib.pyplot as plt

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

autoencoder, encoder, history = train_autoencoder(X_train, X_test)

plt.plot(history.history["loss"], label="train loss")
plt.plot(history.history["val_loss"], label="val loss")
plt.xlabel("epoch")
plt.ylabel("MSE")
plt.legend()
plt.title("Autoencoder reconstruction loss")
plt.savefig("ml/autoencoder_loss.png")
plt.show()
print("Final train loss:", history.history["loss"][-1])
print("Final val loss:", history.history["val_loss"][-1])