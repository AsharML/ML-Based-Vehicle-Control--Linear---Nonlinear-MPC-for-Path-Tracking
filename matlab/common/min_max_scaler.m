function [scaled_data]= min_max_scaler(data)
    % Check for zero variance in each column
    zero_variance_cols = var(data) == 0;

    % Perform Min-Max scaling for all columns
    scaled_data = data;
    
    non_zero_variance_cols = ~zero_variance_cols;
    
    % Min-Max scaling formula
    scaled_data(:, non_zero_variance_cols) = (data(:, non_zero_variance_cols) - min(data(:, non_zero_variance_cols))) ...
        ./ (max(data(:, non_zero_variance_cols)) - min(data(:, non_zero_variance_cols)));
end