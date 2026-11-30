% Get the weights of the network
net = dlnetwork(layerGraph(net3));
weights = net.Learnables.Value;

%% Specify the directory to save the weights
repo_root = fullfile(fileparts(mfilename('fullpath')), '..', '..');
saveDir = fullfile(repo_root, 'models', 'exported_weights', 'extracted');
if ~exist(saveDir, 'dir')
    mkdir(saveDir);
end

% Loop through each layer's weights
for i = 1:numel(weights)
    % Get the weights of the current layer
    currentWeights = gather(extractdata(weights{i}));
    
    % Convert the weights matrix to a MATLAB-compatible text format
    matlabText="[";
    for n =1 : size(currentWeights,1)
        matlabText=strcat(matlabText,sprintf('%f ', currentWeights(n,:)));
        matlabText=strcat(matlabText,";");
    end
    matlabText=strcat(matlabText,"];");
    
    % Create a text file with the name 'weight_i.txt'
    txtFileName = fullfile(saveDir, ['weight_', num2str(i), '.txt']);

    % Save the MATLAB-compatible text into the text file
    fid = fopen(txtFileName, 'w');
    fprintf(fid, '%s', matlabText);
    fclose(fid);
end