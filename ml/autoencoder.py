from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

N_FEATURES = 19
BOTTLENECK_DIM = 6

def build_autoencoder(lookback: int = 20, n_features: int = N_FEATURES, bottleneck_dim: int = BOTTLENECK_DIM):
    inputs = layers.Input(shape=(lookback, n_features), name="ae_input")

    x = layers.TimeDistributed(layers.Dense(12, activation="relu"), name="enc_dense_1")(inputs)
    bottleneck = layers.TimeDistributed(layers.Dense(bottleneck_dim, activation="relu"), name="bottleneck")(x)

    x = layers.TimeDistributed(layers.Dense(12, activation="relu"), name="dec_dense_1")(bottleneck)
    outputs = layers.TimeDistributed(layers.Dense(n_features, activation="linear"), name="ae_output")(x)

    autoencoder = models.Model(inputs, outputs, name="autoencoder")
    encoder = models.Model(inputs, bottleneck, name="encoder")

    autoencoder.compile(optimizer="adam", loss="mse")
    return autoencoder, encoder


def train_autoencoder(X_train, X_test, epochs: int = 100, batch_size: int = 32):
    autoencoder, encoder = build_autoencoder(lookback=X_train.shape[1], n_features=X_train.shape[2])

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    )

    history = autoencoder.fit(
        X_train, X_train,
        validation_data=(X_test, X_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=1,
    )

    return autoencoder, encoder, history