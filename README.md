# ML-Based Vehicle Control: Linear & Nonlinear MPC for Path Tracking

Course project for **MEC E 610: Machine Learning Control for Engineering Applications**.

This repository implements an end-to-end **data-driven Model Predictive Control (MPC)** pipeline for 2D path tracking on a **Force-Input Vehicle Bicycle Model**, combining Simulink vehicle simulation, neural-network system identification (`src/vehicle_mpc`), and Linear/Nonlinear MPC with wind-disturbance rejection in MATLAB/Simulink (`R2023b`).

---

## System & Control Pipeline

- **Plant (`Bicycle Model - Force Input`):**
  - **Control Inputs ($u$, 3):** Front wheel steering angle (`WxA`, rad), front axle longitudinal force (`FxF`, N), rear axle longitudinal force (`FxR`, N).
  - **Controlled Outputs ($y$, 3):** Vehicle-fixed longitudinal velocity ($\dot{X}$, m/s), lateral velocity ($\dot{Y}$, m/s), and yaw angle ($\psi$, rad), integrated to $(X, Y)$ for 2D/3D trajectory tracking.
- **Stage 1 — System Excitation ([docs/reports/phase1_report.pdf](docs/reports/phase1_report.pdf)):**
  - Excited the bicycle plant across its operating envelope using step, stair, repeating sequence, chirp, band-limited white noise, PRBS, and RGS signals (>360,000 samples collected across excitation runs).
- **Stage 2 — ML System Identification ([docs/reports/phase2_report.pdf](docs/reports/phase2_report.pdf)):**
  - Benchmarked **ANN**, **DNN**, **RNN**, **LSTM**, and **GRU** architectures with past inputs only vs. past inputs + past outputs (NARX-style windowing).
  - Tuned hyperparameters with Bayesian optimization (`BayesSearchCV`) and validated via K-fold cross-validation (`K = 3, 5, 10`).
- **Stage 3 — Linear & Nonlinear MPC ([docs/reports/phase3_report.pdf](docs/reports/phase3_report.pdf), [docs/reports/final_report.pdf](docs/reports/final_report.pdf)):**
  - **Linear MPC (`matlab/lmpc/`):** Discrete state-space model identified via ARX (`Ts = 0.1 s`, prediction horizon `p = 75`, control horizon `m = 2`) in `MPC.slx`.
  - **Nonlinear MPC (`matlab/nmpc/`):** Exported **NARX DNN** (`Model_ANN.m`) and **GRU** (`Model_GRU.m`) models integrated with MATLAB `nlmpc` (`Ts = 0.1 s`, `p = 20`, `m = 3`, SQP solver) across `Load_NLMPC_ANN.slx`, `Load_NLMPC_GRU.slx` (with a Stateflow `GRU_function` hidden-state observer), and `Load_NLMPC_ANN_WIND.slx` (with a cosine-shaped lateral wind-gust measured disturbance).

---

## Key Results

### Phase 2: Impact of Past Outputs on Test Error
| Model | Past Inputs Only (RMSE / MSE) | With Past Outputs (RMSE / MSE) |
| :--- | :---: | :---: |
| **ANN** | 0.372 / 0.138 | 0.0978 / 0.0095 |
| **DNN (NARX)** | 0.317 / 0.106 | 0.0874 / 0.0076 |
| **RNN** | 0.465 / 0.216 | 0.0332 / 0.0011 |
| **LSTM** | 0.453 / 0.206 | 0.0303 / 0.0009 |
| **GRU** | 0.454 / 0.206 | **0.0115 / 0.0001** |

### Phase 3: Closed-Loop Prediction RMSE Comparison
| Model | $\dot{X}$ (m/s) | $\dot{Y}$ (m/s) | Yaw $\psi$ (rad) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Linear (ARX)** | 0.0159 | 0.0031 | 0.0155 | Fastest runtime (~10 s); limited on sharp maneuvers |
| **DNN (NARX)** | 0.0149 | 0.0026 | 0.0147 | Enforces constraints; handles wind gust as MD |
| **GRU** | **0.0136** | **0.0024** | **0.0133** | Best tracking accuracy; highest runtime (~70 s) |

### Exported MATLAB Function Validation ($\dot{X}$)
| Keras vs. Exported MATLAB Function | Exported MATLAB Function vs. Ground Truth |
| :---: | :---: |
| ![Keras vs MATLAB](assets/Model%20validation%202.png) | ![MATLAB vs Target](assets/target%20Validation2.png) |

---

## Repository Structure

```text
ML-Based-Vehicle-Control--Linear---Nonlinear-MPC-for-Path-Tracking/
├── README.md
├── LICENSE
├── .gitignore
├── environment.yml
├── pyproject.toml
├── assets/                                    # Validation plots for README
├── docs/
│   ├── reports/                               # Phase 1–3 and final PDF reports
│   └── operational_limits_calc.xlsx
├── src/vehicle_mpc/
│   ├── data.py                                # Min-max scaling & sliding windows
│   ├── models.py                              # ANN, NARX DNN, RNN, LSTM, GRU builders
│   ├── tuning.py                              # BayesSearchCV & K-fold cross-validation
│   └── export.py                              # Keras weights -> standalone MATLAB functions
├── notebooks/                                 # Ordered workflow (01–05) calling src/vehicle_mpc
├── matlab/
│   ├── startup.m                              # Single entry point adding all MATLAB subfolders
│   ├── common/                                # sigmoid.m, relu.m, min_max_scaler.m, data helpers
│   ├── models/                                # Model_ANN.m, Model_GRU.m, exported_*.m, import utils
│   ├── lmpc/                                  # ARX.m, LMPC.m, MPC.slx, ModelCheck_LMPC.slx
│   ├── nmpc/                                  # NLMPC.m, NLMPC_WIND.m, NLMPC_GRU.m, Load_NLMPC_*.slx
│   └── plotting/                              # Unified ToWorkspace.m for LMPC & NMPC
├── models/
│   ├── narx_dnn/final.keras                   # Final 12-input tanh NARX DNN
│   └── gru/                                   # final.keras (8-unit Simulink GRU) & phase2_18unit.keras
├── scripts/
│   ├── export_weights.py                      # Re-export Keras models -> matlab/models/exported_*.m
│   ├── test_gru_inference.py                  # Quick GRU inference check
│   └── run_all_mpc.m                          # Runs startup.m + all four MPC simulations
├── tests/                                     # pytest: windowing, scaling, Keras-vs-exported parity
└── data/README.md                             # Guide for excluded raw CSV/XLSX datasets
```

---

## How to Run

### 1. Closed-Loop MPC Simulations (MATLAB / Simulink R2023b)
Requires **Simulink**, **Control System Toolbox**, **Model Predictive Control Toolbox**, and **Vehicle Dynamics Blockset** (plus **Aerospace Blockset** for `NLMPC_WIND` and **System Identification Toolbox** if re-running `ARX.m`).

All closed-loop simulations run **without external datasets**:
```matlab
run('matlab/startup.m')

LMPC          % Linear MPC (MPC.slx)
NLMPC         % Nonlinear MPC - ANN/dynamic model (Load_NLMPC_ANN.slx)
NLMPC_WIND    % Nonlinear MPC with lateral wind gust (Load_NLMPC_ANN_WIND.slx)
NLMPC_GRU     % Nonlinear MPC - 8-unit GRU (Load_NLMPC_GRU.slx)

ToWorkspace   % Plot trajectory, MPC cost, and closed-loop tracking
```
Or run all four sequentially via `scripts/run_all_mpc.m`.

> **Model notes:**
> - [Model_ANN.m](matlab/models/Model_ANN.m) evaluates the 4-layer `tanh` DNN (`out4`) while routing `output`/`x_new` through the simplified dynamic update; the standalone pure-neural-network forward pass is available in [ANN_functionModified_N.m](matlab/models/ANN_functionModified_N.m) and [exported_narx_dnn.m](matlab/models/exported_narx_dnn.m).
> - `Load_NLMPC_GRU.slx` uses `nx = 11` (3 system outputs + 8 GRU hidden states) with [Model_GRU.m](matlab/models/Model_GRU.m) and [sigmoid.m](matlab/common/sigmoid.m).

### 2. Python Package, Weight Export, & Tests
Create the environment (or install in editable mode into an existing TensorFlow `2.14` Python environment):
```bash
conda env create -f environment.yml
conda activate vehicle-mpc
```
Or with pip:
```bash
pip install -e ".[dev]"
```

Run tests and scripts:
```bash
pytest
python scripts/export_weights.py
python scripts/test_gru_inference.py
```

Raw excitation datasets (>350 MB) are omitted from Git; see [data/README.md](data/README.md) before running `matlab/lmpc/ARX.m` or `notebooks/01_data_preparation.ipynb`–`04_narx_reoptimization_and_export.ipynb`.
