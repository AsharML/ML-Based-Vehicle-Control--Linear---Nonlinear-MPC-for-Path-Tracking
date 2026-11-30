"""Data scaling and sliding-window dataset builders for NARX and RNN models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def min_max_scale(
    train_data: np.ndarray, test_data: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None, MinMaxScaler]:
    """Fit a MinMaxScaler on ``train_data`` and transform train (and optional test) arrays."""
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_data)
    test_scaled = scaler.transform(test_data) if test_data is not None else None
    return train_scaled, test_scaled, scaler


def _build_lag_windows(arr: np.ndarray, lookback: int, step: int) -> np.ndarray:
    """Collect lagged slices ``arr[i - k]`` for ``k in range(step, step*lookback + 1, step)``."""
    return np.array(
        [
            [arr[i - lag] for lag in range(step, step * lookback + 1, step)]
            for i in range(lookback, len(arr))
        ]
    )


def generate_narx_windows(
    data_y: np.ndarray,
    lookback_y: int,
    data_x: np.ndarray,
    lookback_x: int,
    step: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build lagged past-output, lagged past-input, and target arrays for NARX models.

    Requires ``len(data_y) == len(data_x)`` and ``lookback_y * step <= len(data_y)``.
    """
    if len(data_y) < max(lookback_y, lookback_x) * step:
        raise ValueError("Input sequence is shorter than lookback * step.")
    features_y = _build_lag_windows(data_y, lookback_y, step)
    features_x = _build_lag_windows(data_x, lookback_x, step)
    targets = np.array(data_y[lookback_y:])
    return features_y, features_x, targets


def generate_sequence_windows(
    data: np.ndarray,
    lookback: int,
    min_index: int = 0,
    max_index: int | None = None,
    delay: int = 1,
    input_cols: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 3D sliding-window tensors ``(samples, timesteps, features)`` for RNN/GRU/LSTM."""
    end = len(data) if max_index is None else max_index
    data_x, data_y, targets = [], [], []
    stop = end - lookback - delay + 1
    for i in range(min_index + delay + lookback, stop):
        data_x.append(data[i - lookback : i : delay, :input_cols])
        data_y.append(data[i - lookback - delay : i - delay : delay, input_cols:])
        targets.append([data[i - 1, input_cols:]])
    return np.array(data_x), np.array(data_y), np.array(targets)


def _stack_narx_features(features_y: np.ndarray, features_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flatten lagged inputs/outputs into 2D feature matrices (input-only and full NARX)."""
    flat_y = features_y.reshape(features_y.shape[0], -1)
    flat_x = features_x.reshape(features_x.shape[0], -1)
    return np.column_stack([flat_x, flat_y]), flat_x


def prepare_datasets_from_excel(
    directory_path: str | Path,
    lookhead: int = 3,
    step: int = 2,
    train_ratio: float = 0.8,
) -> dict[str, np.ndarray]:
    """Load all ``*Data*.xlsx`` workbooks and construct NARX and sequence train/test splits."""
    directory = Path(directory_path)
    data_files = sorted(p for p in directory.iterdir() if "Data" in p.name and p.suffix == ".xlsx")
    if not data_files:
        raise FileNotFoundError(f"No *Data*.xlsx files found in {directory}")

    buckets: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "train_features_narx",
            "train_features_input_only",
            "train_targets_narx",
            "test_features_narx",
            "test_features_input_only",
            "test_targets_narx",
            "train_features_seq",
            "train_targets_seq",
            "test_features_seq",
            "test_targets_seq",
        )
    }

    for file_path in data_files:
        xls = pd.ExcelFile(file_path)
        for sheet_name in xls.sheet_names:
            df = xls.parse(sheet_name)
            df = df.drop(columns=df.columns[-1])
            arr = df.to_numpy()
            split = int(arr.shape[0] * train_ratio)

            x_tr, y_tr = arr[:split, :3], arr[:split, 3:]
            x_te, y_te = arr[split:, :3], arr[split:, 3:]
            x_tr_s, x_te_s, _ = min_max_scale(x_tr, x_te)
            y_tr_s, y_te_s, _ = min_max_scale(y_tr, y_te)

            tr_fy, tr_fx, tr_t = generate_narx_windows(y_tr_s, lookhead, x_tr_s, lookhead, step=step)
            te_fy, te_fx, te_t = generate_narx_windows(y_te_s, lookhead, x_te_s, lookhead, step=step)
            tr_narx, tr_in = _stack_narx_features(tr_fy, tr_fx)
            te_narx, te_in = _stack_narx_features(te_fy, te_fx)

            buckets["train_features_narx"].append(tr_narx)
            buckets["train_features_input_only"].append(tr_in)
            buckets["train_targets_narx"].append(tr_t)
            buckets["test_features_narx"].append(te_narx)
            buckets["test_features_input_only"].append(te_in)
            buckets["test_targets_narx"].append(te_t)

            tr_seq_s, te_seq_s, _ = min_max_scale(arr[:split], arr[split:])
            tr_sx, tr_sy, tr_st = generate_sequence_windows(tr_seq_s, lookback=lookhead, delay=1)
            te_sx, te_sy, te_st = generate_sequence_windows(te_seq_s, lookback=lookhead, delay=1)
            buckets["train_features_seq"].append(np.concatenate((tr_sx, tr_sy), axis=2))
            buckets["train_targets_seq"].append(tr_st)
            buckets["test_features_seq"].append(np.concatenate((te_sx, te_sy), axis=2))
            buckets["test_targets_seq"].append(te_st)

    return {k: np.vstack(v) for k, v in buckets.items()}
