"""Export trained Keras MLP/NARX and GRU weights to standalone MATLAB functions."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np


def format_matlab_matrix(arr: np.ndarray, precision: int = 8) -> str:
    """Format a 1D or 2D numpy array as a MATLAB matrix literal."""
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)
    fmt = f"{{:.{precision}f}}"
    rows = [" ".join(fmt.format(val) for val in row) for row in mat]
    return "[" + "; ".join(rows) + "];"


def parse_matlab_matrices(m_source: str) -> dict[str, np.ndarray]:
    """Parse ``NAME = [ ... ];`` numeric matrix definitions from MATLAB source code."""
    pattern = re.compile(r"\b([A-Za-z_]\w*)\s*=\s*\[(.*?)\];", re.S)
    matrices: dict[str, np.ndarray] = {}
    for name, body in pattern.findall(m_source):
        rows = [r.strip() for r in body.strip().split(";") if r.strip()]
        if not rows:
            continue
        try:
            matrices[name] = np.array(
                [[float(tok) for tok in row.replace(",", " ").split()] for row in rows],
                dtype=np.float64,
            )
        except ValueError:
            # Skip non-numeric expressions such as output concatenation [output(1,:); ...]
            continue
    return matrices


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _apply_activation(x: np.ndarray, activation: str) -> np.ndarray:
    if activation == "tanh":
        return np.tanh(x)
    if activation == "relu":
        return np.maximum(x, 0.0)
    if activation == "linear":
        return x
    raise ValueError(f"Unsupported activation {activation!r}")


def export_mlp_to_matlab(
    keras_model,
    output_path: str | Path,
    func_name: str | None = None,
) -> Path:
    """Export a sequential Dense Keras model to a standalone MATLAB forward-pass function."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fn = func_name or out_file.stem

    dense_layers = [layer for layer in keras_model.layers if layer.__class__.__name__ == "Dense"]
    if not dense_layers:
        raise ValueError("No Dense layers found in model.")

    lines = [
        f"function output = {fn}(xt)",
        f"% {fn} Auto-generated from Keras MLP/NARX model.",
        "% xt: column vector of shape (input_dim, 1) or matrix (input_dim, N).",
        "",
    ]

    for idx, layer in enumerate(dense_layers, start=1):
        kernel, bias = layer.get_weights()
        lines.append(f"W_fc{idx} = {format_matlab_matrix(kernel.T)}")
        lines.append(f"b_fc{idx} = {format_matlab_matrix(bias.reshape(-1, 1))}")
    lines.append("")

    prev = "xt"
    for idx, layer in enumerate(dense_layers, start=1):
        act = layer.get_config().get("activation", "linear")
        linear_expr = f"W_fc{idx} * {prev} + b_fc{idx}"
        out_var = f"out{idx}"
        if act == "tanh":
            lines.append(f"{out_var} = tanh({linear_expr});")
        elif act == "relu":
            lines.append(f"{out_var} = max({linear_expr}, 0);")
        elif act == "linear":
            lines.append(f"{out_var} = {linear_expr};")
        else:
            raise ValueError(f"Unsupported Dense activation for MATLAB export: {act!r}")
        prev = out_var

    lines.append(f"output = {prev};")
    lines.append("end")
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_file


def export_gru_to_matlab(
    keras_model,
    output_path: str | Path,
    func_name: str | None = None,
) -> Path:
    """Export a single-layer Keras GRU + Dense model to a MATLAB step function.

    Keras stores GRU gates in ``[z, r, h]`` order with ``reset_after=True``; this
    exporter reorders them into ``[r, z, h]`` to match ``matlab/models/Model_GRU.m``.
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fn = func_name or out_file.stem

    gru_layers = [layer for layer in keras_model.layers if layer.__class__.__name__ == "GRU"]
    dense_layers = [layer for layer in keras_model.layers if layer.__class__.__name__ == "Dense"]
    if len(gru_layers) != 1 or len(dense_layers) != 1:
        raise ValueError("Expected exactly 1 GRU layer and 1 Dense output layer.")

    gru_layer = gru_layers[0]
    cfg = gru_layer.get_config()
    if not cfg.get("reset_after", True):
        raise ValueError("Only reset_after=True Keras GRU layers are supported.")

    w_in, w_rec, bias = gru_layer.get_weights()
    w_dense, b_dense = dense_layers[0].get_weights()

    # Reorder Keras [z, r, h] -> MATLAB [r, z, h]
    wz, wr, wh = np.split(w_in.T, 3, axis=0)
    rz, rr, rh = np.split(w_rec.T, 3, axis=0)
    bwz, bwr, bwh = np.split(bias[0], 3)
    brz, brr, brh = np.split(bias[1], 3)

    w_input_m = np.vstack([wr, wz, wh])
    w_recurrent_m = np.vstack([rr, rz, rh])
    bias_m = np.concatenate([bwr, bwz, bwh, brr, brz, brh]).reshape(-1, 1)

    lines = [
        f"function [x_new, output] = {fn}(x, u)",
        f"% {fn} Auto-generated single-step GRU state transition and output.",
        "% x: [y_prev (3); h_prev (units)], u: current feature vector (input_dim, 1).",
        "",
        "h_t = x(4:end);",
        f"W_input = {format_matlab_matrix(w_input_m)}",
        f"W_recurrent = {format_matlab_matrix(w_recurrent_m)}",
        f"W_dense = {format_matlab_matrix(w_dense.T)}",
        f"bias = {format_matlab_matrix(bias_m)}",
        f"b_dense = {format_matlab_matrix(b_dense.reshape(-1, 1))}",
        "",
        "W_is = size(W_input, 1) / 3;",
        "W_r = W_input(1:W_is, :);",
        "W_z = W_input(W_is + 1:2 * W_is, :);",
        "W_h = W_input(2 * W_is + 1:end, :);",
        "",
        "R_r = W_recurrent(1:W_is, :);",
        "R_z = W_recurrent(W_is + 1:2 * W_is, :);",
        "R_h = W_recurrent(2 * W_is + 1:end, :);",
        "",
        "BW_r = bias(1:W_is, :);",
        "BW_z = bias(W_is + 1:2 * W_is, :);",
        "BW_h = bias(2 * W_is + 1:3 * W_is, :);",
        "BR_r = bias(3 * W_is + 1:4 * W_is, :);",
        "BR_z = bias(4 * W_is + 1:5 * W_is, :);",
        "BR_h = bias(5 * W_is + 1:end, :);",
        "",
        "r_t = sigmoid(W_r * u + R_r * h_t + BW_r + BR_r);",
        "z_t = sigmoid(W_z * u + R_z * h_t + BW_z + BR_z);",
        "h_t_hat = tanh(W_h * u + r_t .* (R_h * h_t + BR_h) + BW_h);",
        "h_t = (1 - z_t) .* h_t_hat + z_t .* h_t;",
        "",
        "output = W_dense * h_t + b_dense;",
        "x_new = [output(1, :); output(2, :); output(3, :); h_t];",
        "end",
    ]
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_file


def numpy_mlp_forward(
    matrices: dict[str, np.ndarray],
    x: np.ndarray,
    hidden_activation: str = "tanh",
) -> np.ndarray:
    """Evaluate parsed MATLAB ``W_fc*`` / ``b_fc*`` matrices on batch ``(N, input_dim)``."""
    layer_indices = sorted(
        int(k.removeprefix("W_fc"))
        for k in matrices
        if k.startswith("W_fc") and k.removeprefix("W_fc").isdigit()
    )
    if not layer_indices:
        raise ValueError("No W_fc* matrices found.")

    a = np.asarray(x, dtype=np.float64).T
    for idx in layer_indices:
        w = matrices[f"W_fc{idx}"]
        b = matrices[f"b_fc{idx}"]
        z = w @ a + b
        act = "linear" if idx == layer_indices[-1] else hidden_activation
        a = _apply_activation(z, act)
    return a.T


def numpy_gru_forward(matrices: dict[str, np.ndarray], sequences: np.ndarray) -> np.ndarray:
    """Evaluate parsed MATLAB GRU matrices on batch ``(N, timesteps, input_dim)``."""
    w_in = matrices["W_input"]
    w_rec = matrices["W_recurrent"]
    w_dense = matrices["W_dense"]
    bias = matrices["bias"].reshape(-1)
    b_dense = matrices["b_dense"].reshape(-1)

    units = w_in.shape[0] // 3
    w_r, w_z, w_h = np.split(w_in, 3, axis=0)
    r_r, r_z, r_h = np.split(w_rec, 3, axis=0)
    bw_r, bw_z, bw_h, br_r, br_z, br_h = np.split(bias, 6)

    outputs = []
    for seq in np.asarray(sequences, dtype=np.float64):
        h = np.zeros(units, dtype=np.float64)
        for u in seq:
            r_t = _sigmoid(w_r @ u + r_r @ h + bw_r + br_r)
            z_t = _sigmoid(w_z @ u + r_z @ h + bw_z + br_z)
            h_hat = np.tanh(w_h @ u + r_t * (r_h @ h + br_h) + bw_h)
            h = (1.0 - z_t) * h_hat + z_t * h
        outputs.append(w_dense @ h + b_dense)
    return np.array(outputs, dtype=np.float64)
