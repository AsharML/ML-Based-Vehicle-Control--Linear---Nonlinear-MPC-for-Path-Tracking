"""Unit tests for Keras model builders."""

import numpy as np
import pytest

from vehicle_mpc.models import (
    build_ann,
    build_gru,
    build_lstm,
    build_narx_dnn,
    build_recurrent,
    build_rnn,
)


def test_build_ann_and_narx_dnn_output_shapes():
    x = np.zeros((4, 12), dtype=np.float32)
    ann = build_ann(input_dim=12)
    dnn = build_narx_dnn(input_dim=12, use_batchnorm=True, dropout_rate=0.2)
    assert ann(x).shape == (4, 3)
    assert dnn(x, training=False).shape == (4, 3)


@pytest.mark.parametrize("builder", [build_rnn, build_lstm, build_gru])
def test_recurrent_builders_output_shapes(builder):
    x = np.zeros((3, 10, 6), dtype=np.float32)
    model = builder(timesteps=10, num_features=6, units=8)
    assert model(x).shape == (3, 3)


def test_build_recurrent_rejects_invalid_cell():
    with pytest.raises(ValueError):
        build_recurrent("transformer", timesteps=10, num_features=6)
