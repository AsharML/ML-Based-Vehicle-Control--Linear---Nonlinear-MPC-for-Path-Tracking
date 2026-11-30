# Data Directory

Raw datasets and large binary artifacts (>350 MB total) are excluded from Git tracking so the repository stays lightweight.

## Files Expected by Offline Scripts & Notebooks

| File | Used By | Notes |
| :--- | :--- | :--- |
| `Data.xlsx`, `Data1.xlsx`, `Data2.xlsx` | `notebooks/01_data_preparation.ipynb`, `matlab/common/ProcessData.m` | Phase 1 multi-signal excitation datasets (>360k samples). |
| `train_features_3step.csv`, `train_targets_3step.csv` | `matlab/lmpc/ARX.m` | 3-step windowed NARX CSVs generated via `01_data_preparation.ipynb` (`lookhead = 3`). |
| `train_features_narx.csv`, `train_targets_narx.csv`, `test_features_narx.csv`, `test_targets_narx.csv` | `notebooks/02..04`, `matlab/models/NARX_Import.m`, `matlab/models/Narx_Model.m` | Windowed NARX training/testing splits. |
| `train_features_lstm_data.csv`, `train_target_lstm_data.csv`, `test_features_lstm_data.csv`, `test_target_lstm_data.csv` | `notebooks/02..04`, `scripts/test_gru_inference.py`, `matlab/models/GRU_Import.m` | 3D sequence tensors `(N, timesteps, 6)` flattened to CSV. |
| `trained_net.mat` | Optional (`NLMPC.m` / `NARX_Import.m`) | 32.8 MB MATLAB workspace dump containing feature/target arrays and predictions. |

Place copies of any required CSV/XLSX files in this `data/` directory before running `ARX.m`, `ProcessData.m`, or `01_data_preparation.ipynb`–`04_narx_reoptimization_and_export.ipynb`. Closed-loop Simulink MPC controllers (`LMPC.m`, `NLMPC.m`, `NLMPC_WIND.m`, `NLMPC_GRU.m`) and `pytest` unit/parity tests run without external datasets.
