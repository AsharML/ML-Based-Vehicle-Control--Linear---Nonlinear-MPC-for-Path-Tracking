"""Run inference with the final GRU model on dataset CSV (if present) or synthetic input."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    model = tf.keras.models.load_model(repo_root / "models" / "gru" / "final.keras")

    csv_path = repo_root / "data" / "train_features_lstm_data.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        features = np.asarray(df.iloc[:, 1:], dtype=np.float32).reshape(-1, 10, 6)
        print(f"Loaded {csv_path.name}: shape={features.shape}")
    else:
        features = np.random.default_rng(0).uniform(size=(16, 10, 6)).astype(np.float32)
        print(f"{csv_path} not found; running synthetic batch with shape={features.shape}")

    preds = model.predict(features, verbose=0)
    print("Predictions shape:", preds.shape)
    print("First 3 predictions:\n", preds[:3])


if __name__ == "__main__":
    main()
