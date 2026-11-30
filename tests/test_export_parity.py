"""Parity tests verifying exported MATLAB weight matrices match Keras predictions."""

from pathlib import Path

import numpy as np
import tensorflow as tf

from vehicle_mpc.export import (
    export_gru_to_matlab,
    export_mlp_to_matlab,
    numpy_gru_forward,
    numpy_mlp_forward,
    parse_matlab_matrices,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_narx_keras_vs_exported_matlab_parity(tmp_path):
    model_path = REPO_ROOT / "models" / "narx_dnn" / "final.keras"
    model = tf.keras.models.load_model(model_path)

    exported_file = export_mlp_to_matlab(model, tmp_path / "exported_narx_dnn.m")
    matrices = parse_matlab_matrices(exported_file.read_text(encoding="utf-8"))

    x = np.random.default_rng(123).normal(size=(10, 12)).astype(np.float32)
    keras_preds = model.predict(x, verbose=0)
    matlab_preds = numpy_mlp_forward(matrices, x, hidden_activation="tanh")
    assert np.allclose(keras_preds, matlab_preds, atol=1e-5)


def test_gru_keras_vs_exported_matlab_parity(tmp_path):
    model_path = REPO_ROOT / "models" / "gru" / "final.keras"
    model = tf.keras.models.load_model(model_path)

    exported_file = export_gru_to_matlab(model, tmp_path / "exported_gru.m")
    matrices = parse_matlab_matrices(exported_file.read_text(encoding="utf-8"))

    x = np.random.default_rng(456).normal(size=(10, 10, 6)).astype(np.float32)
    keras_preds = model.predict(x, verbose=0)
    matlab_preds = numpy_gru_forward(matrices, x)
    assert np.allclose(keras_preds, matlab_preds, atol=1e-5)


def test_checked_in_exported_matlab_models_match_keras():
    narx_m = REPO_ROOT / "matlab" / "models" / "exported_narx_dnn.m"
    gru_m = REPO_ROOT / "matlab" / "models" / "exported_gru.m"
    assert narx_m.exists(), "Run scripts/export_weights.py to generate exported_narx_dnn.m"
    assert gru_m.exists(), "Run scripts/export_weights.py to generate exported_gru.m"

    rng = np.random.default_rng(789)

    narx_model = tf.keras.models.load_model(REPO_ROOT / "models" / "narx_dnn" / "final.keras")
    x_narx = rng.normal(size=(6, 12)).astype(np.float32)
    narx_mats = parse_matlab_matrices(narx_m.read_text(encoding="utf-8"))
    assert np.allclose(narx_model.predict(x_narx, verbose=0), numpy_mlp_forward(narx_mats, x_narx), atol=1e-5)

    gru_model = tf.keras.models.load_model(REPO_ROOT / "models" / "gru" / "final.keras")
    x_gru = rng.normal(size=(6, 10, 6)).astype(np.float32)
    gru_mats = parse_matlab_matrices(gru_m.read_text(encoding="utf-8"))
    assert np.allclose(gru_model.predict(x_gru, verbose=0), numpy_gru_forward(gru_mats, x_gru), atol=1e-5)
