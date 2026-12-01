function [unfolded_featuresY, unfolded_featuresX, unfolded_targets] = GeneratDataNARX(data_y, lookback_y, data_x, lookback_x)
    unfolded_featuresY = [];
    unfolded_featuresX = [];
    unfolded_targets = [];
    
    for i = lookback_y + 1 : size(data_y, 1)
        past_y_data = data_y(i - lookback_y : i - 1, :);
        unfolded_featuresY = cat(3, unfolded_featuresY,past_y_data');
        unfolded_targets = [unfolded_targets; data_y(i, :)];
    end
    
    for i = lookback_x + 1 : size(data_x, 1)
        past_x_data = data_x(i - lookback_x + 1 : i, :);
        unfolded_featuresX = cat(3, unfolded_featuresX, past_x_data');
    end
    %unfolded_featuresY = permute(unfolded_featuresY,[3, 2, 1]);
    %unfolded_featuresX =permute(unfolded_featuresX,[3, 2, 1]);
end
%%
