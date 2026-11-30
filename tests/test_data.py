"""Unit tests for scaling and sliding-window dataset builders."""

import numpy as np
import pytest

from vehicle_mpc.data import generate_narx_windows, generate_sequence_windows, min_max_scale


def test_min_max_scale_fits_on_train_only():
    train = np.array([[0.0, 10.0], [5.0, 20.0], [10.0, 30.0]])
    test = np.array([[5.0, 40.0]])
    tr_s, te_s, _ = min_max_scale(train, test)
    assert np.allclose(tr_s.min(axis=0), [0.0, 0.0])
    assert np.allclose(tr_s.max(axis=0), [1.0, 1.0])
    assert np.allclose(te_s, [[0.5, 1.5]])


def test_generate_narx_windows_shapes_and_alignment():
    n_rows = 20
    x = np.arange(n_rows * 3, dtype=np.float64).reshape(n_rows, 3)
    y = (np.arange(n_rows * 3, dtype=np.float64) + 100.0).reshape(n_rows, 3)
    fy, fx, targets = generate_narx_windows(y, lookback_y=3, data_x=x, lookback_x=3, step=2)
    assert fy.shape == (17, 3, 3)
    assert fx.shape == (17, 3, 3)
    assert targets.shape == (17, 3)
    # First row i=3 with step=2 lags: [i-2, i-4, i-6] -> indices [1, -1, -3] wait: check index=3 -> 1, -1
    assert np.allclose(targets[0], y[3])
    assert np.allclose(fx[0, 0], x[3 - 2])


def test_generate_narx_windows_raises_on_short_sequence():
    x = np.zeros((4, 3))
    y = np.zeros((4, 3))
    with pytest.raises(ValueError):
        generate_narx_windows(y, lookback_y=3, data_x=x, lookback_x=3, step=2)


def test_generate_sequence_windows_shapes():
    data = np.arange(30 * 6, dtype=np.float64).reshape(30, 6)
    dx, dy, target = generate_sequence_windows(data, lookback=10, delay=1)
    assert dx.shape[1:] == (10, 3)
    assert dy.shape[1:] == (10, 3)
    assert target.shape[1:] == (1, 3)
    assert len(dx) == len(dy) == len(target) == 9
    assert np.allclose(target[0, 0], data[10, 3:])
