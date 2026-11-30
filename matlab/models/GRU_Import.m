clearvars
repo_root = fullfile(fileparts(mfilename('fullpath')), '..', '..');
filepath = fullfile(repo_root, 'models', 'gru', 'final.keras');
%GRU_model = importKerasNetwork(filepath);
GRU_model_2 = importNetworkFromTensorFlow(filepath);
%%
lgraph = layerGraph(GRU_model_2);
%%
data_dir = fullfile(repo_root, 'data');
table = readtable(fullfile(data_dir, 'train_input_data.csv'));
Gru_input = table2array(table);
Gru_input = Gru_input(2:end,2:end);

table = readtable(fullfile(data_dir, 'train_features_lstm_data.csv'));
Gru_input_2=table2array(table);
Gru_input_2 = Gru_input_2(2:end,2:end);
%% Testing the model_1

%Gru_res=reshape(Gru_input, [6, 10,281961]);
tensor_output = GRU_model.predict(Gru_input');

%% Testing the model_2
tensor_output_2=Gru_input_2.predict(Gru_input_2);
%func_output = GRU_function(Gru_res,GRU_model);

%% Plotting

% Initialize weights and biases
W_input = GRU_model.Layers(2, 1).InputWeights;
W_recurrent = GRU_model.Layers(2, 1).RecurrentWeights;
W_dense =GRU_model.Layers(3, 1).Weights;
b = GRU_model.Layers(2, 1).Bias;
b_dense=GRU_model.Layers(3, 1).Bias;
weights = [W_input, W_recurrent, W_dense];

%%
% Convert the Keras model to ONNX format
onnxModel = exportONNXNetwork(GRU_model);

% Save the ONNX model to a file
onnxFileName = 'GRU_model.onnx';
exportONNXNetwork(onnxModel, onnxFileName);
