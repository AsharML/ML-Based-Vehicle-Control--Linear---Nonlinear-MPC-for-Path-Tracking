% Add all repository MATLAB/Simulink subfolders to the MATLAB search path.
matlab_root = fileparts(mfilename('fullpath'));
subfolders = {'common', 'models', 'lmpc', 'nmpc', 'plotting'};
for idx = 1:numel(subfolders)
    addpath(fullfile(matlab_root, subfolders{idx}));
end
fprintf('Added vehicle-mpc MATLAB paths under: %s\n', matlab_root);
