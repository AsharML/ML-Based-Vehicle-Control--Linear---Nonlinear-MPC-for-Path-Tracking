"""Keras neural-network architectures and evaluation utilities."""

from __future__ import annotations

from time import process_time
from typing import Sequence

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

_RECURRENT_CELLS = {
    "rnn": layers.SimpleRNN,
    "lstm": layers.LSTM,
    "gru": layers.GRU,
}


def _compile_regression_model(model: keras.Model, learning_rate: float) -> keras.Model:
    """Compile a regression model with MSE loss, Adam, MAE, and RMSE."""
    model.compile(
        loss=tf.keras.losses.MeanSquaredError(),
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        metrics=["mae", tf.keras.metrics.RootMeanSquaredError()],
    )
    return model


def build_ann(
    input_dim: int,
    hidden_units: Sequence[int] = (128, 64, 32),
    output_dim: int = 3,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Build the baseline feedforward ANN (ReLU + final hidden LeakyReLU)."""
    inputs = keras.Input(shape=(input_dim,))
    x = inputs
    for idx, units in enumerate(hidden_units):
        if idx == len(hidden_units) - 1:
            x = layers.Dense(units)(x)
            x = layers.LeakyReLU()(x)
        else:
            x = layers.Dense(units, activation="relu")(x)
    outputs = layers.Dense(output_dim)(x)
    return _compile_regression_model(keras.Model(inputs=inputs, outputs=outputs), learning_rate)


def build_narx_dnn(
    input_dim: int,
    hidden_units: Sequence[int] = (197, 123, 123, 124),
    activation: str = "tanh",
    use_batchnorm: bool = False,
    dropout_rate: float = 0.0,
    output_dim: int = 3,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Build a multi-layer NARX DNN with optional BatchNormalization and Dropout."""
    model = keras.Sequential([keras.Input(shape=(input_dim,))])
    for idx, units in enumerate(hidden_units):
        model.add(layers.Dense(units, activation=activation))
        if use_batchnorm:
            model.add(layers.BatchNormalization())
        if dropout_rate > 0.0 and idx > 0:
            model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(output_dim))
    return _compile_regression_model(model, learning_rate)


def build_recurrent(
    cell_type: str,
    timesteps: int,
    num_features: int,
    units: int = 18,
    output_dim: int = 3,
    learning_rate: float = 0.0085,
) -> keras.Model:
    """Build a single-layer RNN, LSTM, or GRU sequence-to-vector regression model."""
    key = cell_type.lower()
    if key not in _RECURRENT_CELLS:
        raise ValueError(f"Unknown cell_type {cell_type!r}; expected one of {tuple(_RECURRENT_CELLS)}.")
    cell_cls = _RECURRENT_CELLS[key]
    inputs = layers.Input(shape=(timesteps, num_features))
    x = cell_cls(units, return_sequences=False)(inputs)
    outputs = layers.Dense(output_dim)(x)
    return _compile_regression_model(keras.Model(inputs=inputs, outputs=outputs), learning_rate)


def build_gru(
    timesteps: int,
    num_features: int,
    units: int = 18,
    output_dim: int = 3,
    learning_rate: float = 0.0085,
) -> keras.Model:
    """Convenience builder for the GRU vehicle dynamics model."""
    return build_recurrent("gru", timesteps, num_features, units, output_dim, learning_rate)


def build_lstm(
    timesteps: int,
    num_features: int,
    units: int = 8,
    output_dim: int = 3,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Convenience builder for the LSTM vehicle dynamics model."""
    return build_recurrent("lstm", timesteps, num_features, units, output_dim, learning_rate)


def build_rnn(
    timesteps: int,
    num_features: int,
    units: int = 8,
    output_dim: int = 3,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Convenience builder for the SimpleRNN vehicle dynamics model."""
    return build_recurrent("rnn", timesteps, num_features, units, output_dim, learning_rate)


def evaluate_predictions(
    model: keras.Model, samples: np.ndarray, targets: np.ndarray, batch_size: int = 64
) -> dict[str, float | np.ndarray]:
    """Run inference and return MAE, RMSE, MSE, MAPE, runtime, and predictions."""
    start = process_time()
    y_hat = model.predict(samples, batch_size=batch_size, verbose=0)
    elapsed = process_time() - start

    err = targets - y_hat
    mse = float(np.mean(np.square(err)))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    mape = float(tf.keras.losses.MeanAbsolutePercentageError()(targets, y_hat).numpy())
    return {
        "y_hat": y_hat,
        "mae": mae,
        "rmse": rmse,
        "mse": mse,
        "mape": mape,
        "runtime_sec": elapsed,
    }
