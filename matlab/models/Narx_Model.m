
data_dir = fullfile(fileparts(mfilename('fullpath')), '..', '..', 'data');
features = readmatrix(fullfile(data_dir, 'train_features_narx.csv'));  % N x 12 matrix
targets = readmatrix(fullfile(data_dir, 'train_targets_narx.csv'));    % N x 3 matrix

val_features = readmatrix(fullfile(data_dir, 'test_features_narx.csv'));
val_targets = readmatrix(fullfile(data_dir, 'test_targets_narx.csv'));

% Convert to dlnetwork
%dlnet_1 = dlnetwork(net_1);

% Define training options
options = trainingOptions('adam', ...
    'MaxEpochs', 50, ...
    'MiniBatchSize', 32, ...
    'ValidationData', {val_features, val_targets}, ...
    'Plots', 'training-progress');

% Train the model
trained_net = trainnet(features, targets, net_1,'mse', options);

% Make predictions
predictions = predict(dlnet_1, val_features');

