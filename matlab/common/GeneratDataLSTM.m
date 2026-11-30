function [dataX, dataY, target] = GeneratDataLSTM(data_lstm, lookback, min_index, max_index, delay)
    dataX = [];
    dataY = [];
    target = [];
    
    for i = min_index + delay + lookback : max_index
        if i > max_index
            break;
        end
        dataX = cat(3, dataX, data_lstm(i - lookback + 1 : delay : i, 1:3));
        dataY = cat(3, dataY, data_lstm(i - lookback - delay + 1 : delay : i - delay, 4:end));
        target = [target; data_lstm(i, 4:end)];
    end
    
    % Permute the dimensions to achieve the desired shape
    dataX = permute(dataX, [3, 1, 2]);
    dataY = permute(dataY, [3, 1, 2]);
    %target = permute(target, [3, 1, 2]);
end

