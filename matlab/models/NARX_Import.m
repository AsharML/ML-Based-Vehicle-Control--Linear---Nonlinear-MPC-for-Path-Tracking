clc
clearvars
repo_root = fullfile(fileparts(mfilename('fullpath')), '..', '..');
data_dir = fullfile(repo_root, 'data');
filepath = fullfile(repo_root, 'models', 'narx_dnn', 'final.keras');
Narx_model_2 = importKerasNetwork(filepath);
%Narx_model_2 = importNetworkFromTensorFlow(filepath);
%%
net_F = load(fullfile(data_dir, 'trained_net.mat'));
net_F=net_F.trained_net;

%%
table = readtable(fullfile(data_dir, 'train_features_narx.csv'));
Narx_input = table2array(table);
%Narx_input2 = Narx_input(2:end,2:end);

table = readtable(fullfile(data_dir, 'train_targets_narx.csv'));
Narx_target = table2array(table);
%Narx_target = Narx_target(2:end,2:end);
%%
Temp=Narx_input';
u=Temp(1:3,:);
x=Temp;
[~,output] = ANN_functionModified_N(x,u);

%%
%%
table = readtable('test_features_narx_3step.csv');
Narx_input = table2array(table);
Narx_input = Narx_input(2:end,2:end);

table = readtable('test_targets_narx_3step.csv');
Narx_target = table2array(table);
Narx_target = Narx_target(2:end,2:end);


Temp=Narx_input';
u=Temp(1:3,:);
x=Temp;
[~,output] = ANN_functionModified_N_AM(x,u);

%%
output_2=net_F.predict(Narx_input);
%%
% Plot the first column of 'output_data' and 'output_2_data' against 'lengths'
len=1000;
lengths = 1:len;
output_data=output';
output_2_data=Narx_target;
figure(1);
plot(lengths, output_data(1:len, 1), 'LineWidth', 2, 'DisplayName', 'ANN\_function Output');
hold on;
plot(lengths, output_2_data(1:len, 1), 'LineWidth', 2, 'DisplayName', 'Narx\_model\_2 Output');

xlabel('Length');
ylabel('X_dot Value');
title('Comparison of Outputs');
legend('Location', 'Best');
grid on;
hold off;

figure(2);
plot(lengths, output_data(1:len, 2), 'LineWidth', 2, 'DisplayName', 'ANN\_function Output');
hold on;
plot(lengths, output_2_data(1:len, 2), 'LineWidth', 2, 'DisplayName', 'Narx\_model\_2 Output');

xlabel('Length');
ylabel('Y_dot Value');
title('Comparison of Outputs');
legend('Location', 'Best');
grid on;
hold off;

%%
% Plot the first column of 'output_data' and 'output_2_data' against 'lengths'
lengths = 3000;
output_data=output';
output_2_data=Narx_target;
figure(1);
plot(lengths, output_data(1:3000, 1), 'LineWidth', 2, 'DisplayName', 'ANN\_function Output');
hold on;
plot(lengths, output_2_data(1:3000, 1), 'LineWidth', 2, 'DisplayName', 'Target');

xlabel('Length');
ylabel('X_dot Value');
title('Comparison of Outputs');
legend('Location', 'Best');
grid on;
hold off;

figure(2);
plot(lengths, output_data(1:3000, 2), 'LineWidth', 2, 'DisplayName', 'ANN\_function Output');
hold on;
plot(lengths, output_2_data(1:3000, 2), 'LineWidth', 2, 'DisplayName', 'Target');

figure(3);
plot(lengths, output_data(1:3000, 3), 'LineWidth', 2, 'DisplayName', 'ANN\_function Output');
hold on;
plot(lengths, output_2_data(1:3000, 3), 'LineWidth', 2, 'DisplayName', 'Target');

xlabel('Length');
ylabel('Y_dot Value');
title('Comparison of Outputs');
legend('Location', 'Best');
grid on;
hold off;

%%
% Convert tables to arrays
predictionArray = output';
targetArray = Narx_target;

% Calculate mean squared error
mseValue = immse(predictionArray, targetArray);

% Display or use the MSE as needed
fprintf('Mean Squared Error: %.4f\n', mseValue);
