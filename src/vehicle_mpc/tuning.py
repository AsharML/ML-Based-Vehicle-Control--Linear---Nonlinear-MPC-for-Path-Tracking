"""Bayesian hyperparameter optimization and K-fold cross-validation helpers."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn.model_selection import KFold

from .models import build_gru, build_narx_dnn


def optimize_narx_dnn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    n_iter: int = 50,
    cv: int = 5,
    n_jobs: int = -1,
    epochs: int = 20,
    batch_size: int = 64,
) -> Any:
    """Run BayesSearchCV over NARX DNN layer widths and dropout rate."""
    from scikeras.wrappers import KerasRegressor
    from skopt import BayesSearchCV
    from skopt.space import Integer, Real

    input_dim = x_train.shape[1]

    def _builder(InputUnits: int = 197, HiddenLayer1: int = 123, HiddenLayer2: int = 124, dropout_rate: float = 0.25):
        return build_narx_dnn(
            input_dim=input_dim,
            hidden_units=(InputUnits, HiddenLayer1, HiddenLayer1, HiddenLayer2),
            activation="relu",
            use_batchnorm=True,
            dropout_rate=dropout_rate,
        )

    regressor = KerasRegressor(model=_builder, epochs=epochs, batch_size=batch_size, verbose=0)
    search_space = {
        "model__InputUnits": Integer(128, 256),
        "model__HiddenLayer1": Integer(32, 128),
        "model__HiddenLayer2": Integer(32, 128),
        "model__dropout_rate": Real(0.2, 0.3),
    }
    opt = BayesSearchCV(
        regressor,
        search_space,
        n_iter=n_iter,
        cv=cv,
        n_jobs=n_jobs,
        scoring="neg_mean_squared_error",
    )
    opt.fit(x_train, y_train)
    return opt


def optimize_gru(
    x_train: np.ndarray,
    y_train: np.ndarray,
    n_iter: int = 50,
    cv: int = 3,
    n_jobs: int = -1,
    epochs: int = 20,
    batch_size: int = 64,
) -> Any:
    """Run BayesSearchCV over GRU hidden unit count and learning rate."""
    from scikeras.wrappers import KerasRegressor
    from skopt import BayesSearchCV
    from skopt.space import Integer, Real

    timesteps, num_features = x_train.shape[1], x_train.shape[2]

    def _builder(units_number: int = 18, learning_rate: float = 0.0085):
        return build_gru(
            timesteps=timesteps,
            num_features=num_features,
            units=units_number,
            learning_rate=learning_rate,
        )

    regressor = KerasRegressor(model=_builder, epochs=epochs, batch_size=batch_size, verbose=0)
    search_space = {
        "model__units_number": Integer(5, 30),
        "model__learning_rate": Real(1e-4, 1e-2),
    }
    opt = BayesSearchCV(
        regressor,
        search_space,
        n_iter=n_iter,
        cv=cv,
        n_jobs=n_jobs,
        scoring="neg_mean_squared_error",
    )
    opt.fit(x_train, y_train)
    return opt


def kfold_evaluate(
    build_fn: Callable[[], Any],
    x: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    epochs: int = 10,
    batch_size: int = 64,
    random_state: int = 42,
) -> list[float]:
    """Evaluate a Keras model builder using K-fold cross-validation and return fold losses."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_losses: list[float] = []
    for train_idx, val_idx in kf.split(x):
        model = build_fn()
        model.fit(
            x[train_idx],
            y[train_idx],
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(x[val_idx], y[val_idx]),
            verbose=0,
        )
        metrics = model.evaluate(x[val_idx], y[val_idx], verbose=0)
        loss = float(metrics[0]) if isinstance(metrics, (list, tuple)) else float(metrics)
        fold_losses.append(loss)
    return fold_losses
