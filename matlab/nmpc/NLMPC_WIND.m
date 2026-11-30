clc
% clear all
% close all


% global network1
%
% network1 = load(fullfile(fileparts(mfilename('fullpath')), '..', '..', 'data', 'trained_net.mat'));
% network1 = network1.trained_net;

% % Analyze the network and get its equations
% analyzeResult = analyzeNetwork(network1);
% equations = analyzeResult.Equations

%% Nonlinear MPC

nx = 4;
ny = 3;
nu = 4;

% nlobj = nlmpc(nx,ny,nu);
nlobj = nlmpc(nx,ny,'MV', [1 2 3],'MD',4);

%% sampling time

Ts = 0.1;
p = 20;
m = 3;

%% Weights

nlobj.Weights.OutputVariables = [700 100 100];
% nlobj.Weights.ManipulatedVariables = [1, 0, 0];
% nlobj.Weights.ManipulatedVariablesRate = [1, 1, 1];

%% Sover options 

nlobj.Optimization.SolverOptions.Display = 'iter';
nlobj.Optimization.SolverOptions.OptimalityTolerance = 1e-10;
nlobj.Optimization.SolverOptions.StepTolerance = 1e-10;
nlobj.Optimization.SolverOptions.Algorithm = 'sqp';
nlobj.Optimization.SolverOptions.SpecifyObjectiveGradient = true;
nlobj.Optimization.SolverOptions.SpecifyConstraintGradient = true;
nlobj.Optimization.SolverOptions.MaxIterations = 5000;

%% horizon.

nlobj.Ts = Ts;
nlobj.PredictionHorizon = p; 
nlobj.ControlHorizon = m;

%% Constrain Normalaized inputs

nlobj.MV(1).Min = -0.4;
nlobj.MV(1).Max = 0.4;

nlobj.MV(2).Min = -2500;
nlobj.MV(2).Max = 5000;

nlobj.MV(3).Min = -2500;
nlobj.MV(3).Max = 5000;

%% contraint softenning

nlobj.Weights.ECR = 0.001;

%% StateFcn

% nlobj.Model.StateFcn = 'MyLSTMstateFnc';
nlobj.Model.StateFcn = 'Model_ANN';

nlobj.Model.IsContinuousTime = false;

nlobj.Model.OutputFcn = @(x,u) [x(1); x(2); x(3)];

%% validation

x0 = zeros(4,1);
u0 = zeros(3,1);
md0 = 0;

validateFcns(nlobj,x0,u0, md0)

%% Simulink

open('Load_NLMPC_ANN_WIND.slx')
sim('Load_NLMPC_ANN_WIND.slx')

