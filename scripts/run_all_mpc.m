% Run all closed-loop MPC controllers from the repository root or scripts/.

repo_root = fileparts(fileparts(mfilename('fullpath')));
run(fullfile(repo_root, 'matlab', 'startup.m'));

fprintf('\n=== 1/4 Running Linear MPC (MPC.slx) ===\n');
LMPC;

fprintf('\n=== 2/4 Running Nonlinear MPC - ANN (Load_NLMPC_ANN.slx) ===\n');
NLMPC;

fprintf('\n=== 3/4 Running Nonlinear MPC - Wind Disturbance (Load_NLMPC_ANN_WIND.slx) ===\n');
NLMPC_WIND;

fprintf('\n=== 4/4 Running Nonlinear MPC - GRU (Load_NLMPC_GRU.slx) ===\n');
NLMPC_GRU;

fprintf('\nAll MPC simulations finished.\n');
