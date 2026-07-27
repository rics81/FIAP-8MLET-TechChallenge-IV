from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

from ml.data import FEATURE_COLUMNS, TARGET_COLUMNS, LOOKBACK

N_FEATURES = len(FEATURE_COLUMNS)
N_TARGETS = len(TARGET_COLUMNS)
BOTTLENECK_DIM = 8


def build_joint_model(lookback: int = LOOKBACK, n_features: int = N_FEATURES,
                       bottleneck_dim: int = BOTTLENECK_DIM, n_targets: int = N_TARGETS,
                       lstm_units: int = 32, dropout_rate: float = 0.05):
    inputs = layers.Input(shape=(lookback, n_features), name="joint_input")

    # ---- shared encoder (same shape as the standalone autoencoder) ----
    x = layers.TimeDistributed(layers.Dense(12, activation="relu"), name="enc_dense_1")(inputs)
    x = layers.Dropout(dropout_rate, name="enc_dropout")(x)
    bottleneck = layers.TimeDistributed(layers.Dense(bottleneck_dim, activation="relu"), name="bottleneck")(x)

    # ---- decoder head: reconstruction (keeps the encoder honest) ----
    d = layers.TimeDistributed(layers.Dense(12, activation="relu"), name="dec_dense_1")(bottleneck)
    d = layers.Dropout(dropout_rate, name="dec_dropout")(d)
    reconstruction = layers.TimeDistributed(layers.Dense(n_features, activation="linear"), name="reconstruction")(d)

    # ---- LSTM head: prediction (the actual goal) ----
    lstm_out = layers.LSTM(lstm_units, name="lstm")(bottleneck)
    prediction = layers.Dense(n_targets, activation="linear", name="prediction")(lstm_out)

    model = models.Model(inputs, [reconstruction, prediction], name="joint_autoencoder_lstm")
    model.compile(
        optimizer=Adam(learning_rate=0.000025),
        loss={"reconstruction": "mse", "prediction": "mse"},
        loss_weights={"reconstruction": 0.5, "prediction": 1.0},
    )
    return model


def train_joint_model(X_train, y_train, X_test, y_test, epochs: int = 1000, batch_size: int = 16, patience: int = 15):
    model = build_joint_model(lookback=X_train.shape[1], n_features=X_train.shape[2])

    early_stop = EarlyStopping(monitor="val_prediction_loss", mode="min", patience=patience, restore_best_weights=True)

    history = model.fit(
        X_train, {"reconstruction": X_train, "prediction": y_train},
        validation_data=(X_test, {"reconstruction": X_test, "prediction": y_test}),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=1,
    )
    return model, history