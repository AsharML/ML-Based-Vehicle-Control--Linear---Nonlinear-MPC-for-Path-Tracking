"""Export final Keras NARX DNN and GRU models into MATLAB functions and verify parity."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vehicle_mpc.export import (
    export_gru_to_matlab,
    export_mlp_to_matlab,
    numpy_gru_forward,
    numpy_mlp_forward,
    parse_matlab_matrices,
)


def main() -> None:
    narx_model = tf.keras.models.load_model(REPO_ROOT / "models" / "narx_dnn" / "final.keras")
    narx_out = export_mlp_to_matlab(
        narx_model,
        REPO_ROOT / "matlab" / "models" / "exported_narx_dnn.m",
        func_name="exported_narx_dnn",
    )
    rng = np.random.default_rng(0)
    x_narx = rng.normal(size=(8, 12)).astype(np.float32)
    narx_matrices = parse_matlab_matrices(narx_out.read_text(encoding="utf-8"))
    narx_diff = np.max(
        np.abs(narx_model.predict(x_narx, verbose=0) - numpy_mlp_forward(narx_matrices, x_narx))
    )
    print(f"Exported {narx_out.relative_to(REPO_ROOT)} | max abs diff = {narx_diff:.2e}")

    gru_model = tf.keras.models.load_model(REPO_ROOT / "models" / "gru" / "final.keras")
    gru_out = export_gru_to_matlab(
        gru_model,
        REPO_ROOT / "matlab" / "models" / "exported_gru.m",
        func_name="exported_gru",
    )
    x_gru = rng.normal(size=(8, 10, 6)).astype(np.float32)
    gru_matrices = parse_matlab_matrices(gru_out.read_text(encoding="utf-8"))
    gru_diff = np.max(
        np.abs(gru_model.predict(x_gru, verbose=0) - numpy_gru_forward(gru_matrices, x_gru))
    )
    print(f"Exported {gru_out.relative_to(REPO_ROOT)} | max abs diff = {gru_diff:.2e}")


if __name__ == "__main__":
    main()
