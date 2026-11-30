function [output] = GRU_function(input,GRU_model)

% Initialize weights and biases
W_input = GRU_model.Layers(2, 1).InputWeights;
W_recurrent = GRU_model.Layers(2, 1).RecurrentWeights;
W_dense =GRU_model.Layers(3, 1).Weights;
b = GRU_model.Layers(2, 1).Bias;
b_dense=GRU_model.Layers(3, 1).Bias;


% Given shapes
input_weights_shape = size(W_input);
recurrent_weights_shape = size(W_recurrent);
bias_shape = size(b);
input_shape = size(input);

% Initialize hidden state
h_prev = zeros(input_shape(1), input_weights_shape(1));

% Unroll the GRU layer for each time step
for t = 1:input_shape(2)
    % Extract input at time step t
    X_t = squeeze(input(:, t, :));

    % Concatenate input with previous hidden state
    concat_input = [X_t; h_prev];

    % Linear transformation
    Z_t =  W_input *X_t +  W_recurrent *concat_input + b;

    % Update gate (z_t) calculation (sigmoid activation)
    z_t = sigmoid(Z_t(1:54, :));

    % Reset gate (r_t) calculation (sigmoid activation)
    r_t = sigmoid(Z_t(55:end, :));

    % Candidate hidden state (tanh activation)
    h_candidate_t = tanh(Z_t);

    % Compute current hidden state using reset gate
    h_t = (1 - z_t) .* h_candidate_t + z_t .* (r_t .* h_prev);

    % Update previous hidden state for the next iteration
    h_prev = h_t;
end

% Apply the Dense layer
output_before_dense = h_t * W_dense + b_dense;

% Apply activation function
output = sigmoid(output_before_dense);




