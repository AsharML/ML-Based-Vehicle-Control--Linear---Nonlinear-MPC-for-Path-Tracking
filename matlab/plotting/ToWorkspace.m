% Plot trajectory, MPC cost, and velocity/yaw responses from Simulink `out`.
% Supports outputs logged by MPC.slx (LMPC) and Load_NLMPC_*.slx (NMPC).

if ~exist('out', 'var')
    error('Workspace variable "out" not found. Run LMPC, NLMPC, NLMPC_WIND, or NLMPC_GRU first.');
end

fields = out.who;
t_end = 20;
if ismember('tout', fields) && ~isempty(out.tout)
    t_end = double(out.tout(end));
end

% 1. Reference trajectory
if ismember('Xref', fields) && ismember('Yref', fields)
    figure(1);
    plot(squeeze(out.Yref), squeeze(out.Xref), '-r', 'LineWidth', 1.5);
    title('Reference Trajectory');
    xlabel('Y (m)');
    ylabel('X (m)');
    grid on;
elseif ismember('Yref1', fields)
    figure(1);
    plot(squeeze(out.Yref1), '-r', 'LineWidth', 1.5);
    title('Reference Y');
    xlabel('Sample');
    ylabel('Y (m)');
    grid on;
end

% 2. Cost function history
cost_data = [];
for key = {'cost', 'mpcout_cost'}
    if ismember(key{1}, fields)
        cost_data = out.(key{1});
        if isa(cost_data, 'timeseries') || (isstruct(cost_data) && isfield(cost_data, 'Data'))
            cost_data = cost_data.Data;
        end
        break;
    end
end

if ~isempty(cost_data)
    figure(2);
    t_cost = linspace(0, t_end, numel(cost_data));
    plot(t_cost, squeeze(cost_data), '-b', 'LineWidth', 1.5);
    title('MPC Cost Function Value', 'FontSize', 14);
    xlabel('Time (s)', 'FontSize', 14);
    ylabel('Cost Function', 'FontSize', 14);
    grid on;
end

% 3. Output tracking
if ismember('sysout', fields)
    sys = out.sysout;
    if isa(sys, 'timeseries') || (isstruct(sys) && isfield(sys, 'Data'))
        sys = sys.Data;
    end
    t_sys = linspace(0, t_end, size(sys, 1));
    figure(3);
    labels = {'Xdot (m/s)', 'Ydot (m/s)', 'Psi (rad)'};
    for k = 1:min(3, size(sys, 2))
        subplot(3, 1, k);
        plot(t_sys, sys(:, k), '-r', 'LineWidth', 1.2);
        ylabel(labels{k}, 'FontSize', 12);
        grid on;
        if k == 1
            title('NMPC Closed-Loop Outputs', 'FontSize', 14);
        end
    end
    xlabel('Time (s)', 'FontSize', 12);
elseif ismember('Xdot', fields)
    xdot = out.Xdot;
    if isa(xdot, 'timeseries') || (isstruct(xdot) && isfield(xdot, 'Data'))
        xdot = xdot.Data;
    end
    t_x = linspace(0, t_end, numel(xdot));
    figure(3);
    plot(t_x, xdot, '-b', 'LineWidth', 1.5);
    if ismember('Xdot2', fields)
        xdot2 = out.Xdot2;
        if isa(xdot2, 'timeseries') || (isstruct(xdot2) && isfield(xdot2, 'Data'))
            xdot2 = xdot2.Data;
        end
        hold on;
        plot(t_x, xdot2, '--k', 'LineWidth', 1.2);
        legend('Xdot', 'Xdot2');
        hold off;
    end
    title('LMPC Tracking Performance for Xdot', 'FontSize', 14);
    xlabel('Time (s)', 'FontSize', 14);
    ylabel('Xdot (m/s)', 'FontSize', 14);
    grid on;
end
