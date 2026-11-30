% Configure and simulate Nonlinear MPC using the exported 8-unit GRU model.
% States (nx = 11): 3 system outputs [xdot; ydot; psi] + 8 GRU hidden states.

clc

%% Dimensions
nx = 11;
ny = 3;
nu = 3;

nlobj = nlmpc(nx, ny, nu);

%% Sampling time and horizons
Ts = 0.1;
p = 20;
m = 3;

nlobj.Ts = Ts;
nlobj.PredictionHorizon = p;
nlobj.ControlHorizon = m;

%% Weights
nlobj.Weights.OutputVariables = [50 50 50];

%% Solver options
nlobj.Optimization.SolverOptions.Display = 'iter';
nlobj.Optimization.SolverOptions.OptimalityTolerance = 1e-10;
nlobj.Optimization.SolverOptions.StepTolerance = 1e-10;
nlobj.Optimization.SolverOptions.Algorithm = 'sqp';
nlobj.Optimization.SolverOptions.SpecifyObjectiveGradient = true;
nlobj.Optimization.SolverOptions.SpecifyConstraintGradient = true;
nlobj.Optimization.SolverOptions.MaxIterations = 5000;

%% Manipulated variable constraints
nlobj.MV(1).Min = -0.4;
nlobj.MV(1).Max = 0.4;

nlobj.MV(2).Min = -2500;
nlobj.MV(2).Max = 5000;

nlobj.MV(3).Min = -2500;
nlobj.MV(3).Max = 5000;

nlobj.Weights.ECR = 0.001;

%% Prediction model
nlobj.Model.StateFcn = 'Model_GRU';
nlobj.Model.IsContinuousTime = false;
nlobj.Model.OutputFcn = @(x, u) [x(1); x(2); x(3)];

%% Validation
x0 = zeros(nx, 1);
u0 = zeros(nu, 1);
validateFcns(nlobj, x0, u0);

%% Simulink
open('Load_NLMPC_GRU.slx');
tic
sim('Load_NLMPC_GRU.slx');
Runtime_GRU = toc;
