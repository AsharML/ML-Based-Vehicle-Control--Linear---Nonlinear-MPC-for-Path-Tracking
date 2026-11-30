function [train_features_narx,train_targets_narx,train_features_lstm,train_target,...
    test_features_narx,test_targets_narx,test_features_lstm,test_target] = ProcessData()
directory_path = fullfile(fileparts(mfilename('fullpath')), '..', '..', 'data');
    all_files = dir(fullfile(directory_path, '*Data*.xlsx'));
    
    lookhead = 10;
    train_targets_narx_data = [];
    train_features_input_only_NARX_data = [];
    train_features_narx_data = [];
    
    test_targets_narx_data = [];
    test_features_input_only_NARX_data = [];
    test_features_narx_data = [];
    
    train_features_lstm_data = [];
    train_target_lstm_data = [];
    train_features_x_lstm_data = [];
    
    test_features_lstm_data = [];
    test_features_x_lstm_data = [];
    test_target_lstm_data = [];
    
    for file_index = 1:length(all_files)
        file_name = all_files(file_index).name;
        file_path = fullfile(directory_path, file_name);
        xls = xlsread(file_path);
        
        for sheet_index = 1:size(xls, 3)
            data = xls(:, :, sheet_index);
            
            Input = data(:, 1:3);
            Output = data(:, 4:end-1);
            
            split_ratio = floor(0.8 * size(Input, 1));
            
            X_train = Input(1:split_ratio, :);
            y_train = Output(1:split_ratio, :);
            
            X_test = Input(split_ratio + 1:end, :);
            y_test = Output(split_ratio + 1:end, :);
            
            %min_max_scaler = @(x) (x - min(x)) / (max(x) - min(x));
            
            X_train_minmax = min_max_scaler( X_train);
            X_test_minmax = min_max_scaler( X_test);
            Y_train_minmax = min_max_scaler( y_train);
            Y_test_minmax = min_max_scaler( y_test);
            
            delay_y = 1;
            lookback_x = lookhead;
            lookback_y = lookhead;
            
            [train_features_y, train_features_x, train_targets_narx] = GeneratDataNARX(Y_train_minmax, lookback_y, X_train_minmax, lookback_x);
            train_features_narx = [train_features_y, train_features_x];
            
            num_data = size(train_features_narx, 1);
            train_features_narx = reshape(train_features_narx, num_data, []);
            train_features_input_only_NARX = reshape(train_features_x, num_data, []);
            
            [test_features_y, test_features_x, test_targets_narx] = GeneratDataNARX(Y_test_minmax, lookback_y, X_test_minmax, lookback_x);
            test_features_narx = [test_features_y, test_features_x];
            num_data = size(test_features_narx, 1);
            test_features_narx = reshape(test_features_narx, num_data, []);
            test_features_input_only_NARX = reshape(test_features_x, num_data, []);
            
            train_targets_narx_data = [train_targets_narx_data; train_targets_narx];
            train_features_input_only_NARX_data = [train_features_input_only_NARX_data; train_features_input_only_NARX];
            train_features_narx_data = [train_features_narx_data; train_features_narx];
            
            test_targets_narx_data = [test_targets_narx_data; test_targets_narx];
            test_features_input_only_NARX_data = [test_features_input_only_NARX_data; test_features_input_only_NARX];
            test_features_narx_data = [test_features_narx_data; test_features_narx];
            
            data_train_lstm = data(1:split_ratio, 1:end-1);
            data_test_lstm = data(split_ratio + 1:end, 1:end-1);
            
            data_train_lstm_minmax = min_max_scaler( data_train_lstm);
            data_test_lstm_minmax = min_max_scaler( data_test_lstm);
            
            delay = 1;
            dimension = 10;
            lookback = delay * dimension;
            
            min_index_train = 1;
            max_index_train = size(data_train_lstm, 1);
            [train_features_x, train_features_y, train_target] = GeneratDataLSTM(data_train_lstm_minmax, lookback, min_index_train, max_index_train, delay);
            train_features_lstm = [train_features_x, train_features_y];
            
            min_index_test = 1;
            max_index_test = size(data_test_lstm, 1);
            [test_features_x, test_features_y, test_target] = GeneratDataLSTM(data_test_lstm_minmax, lookback, min_index_test, max_index_test, delay);
            test_features_lstm = [test_features_x, test_features_y];
            
            train_features_lstm_data = [train_features_lstm_data; train_features_lstm];
            train_target_lstm_data = [train_target_lstm_data; train_target];
            train_features_x_lstm_data = [train_features_x_lstm_data; train_features_x];
            
            test_features_lstm_data = [test_features_lstm_data; test_features_lstm];
            test_features_x_lstm_data = [test_features_x_lstm_data; test_features_x];
            test_target_lstm_data = [test_target_lstm_data; test_target];
            
        end
    end
            original_shape = size(train_features_narx);
            train_features_narx = permute(reshape(train_features_narx, [original_shape(1) * original_shape(2), original_shape(3)]),[2,1]);
            disp(size(train_features_lstm))
end