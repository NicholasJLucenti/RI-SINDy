%% Hes1 data: RI-SINDy against SINDy variants and ablations (Tables 3-4)
% dM/dt = terms of [1, M, M^2, P, P^2] + xi_R*H(P(t - tau)),   H(u) = 1/(1 + (u/K0)^n)
% dP/dt = terms of [1, M, M^2, P, P^2]
% Hes1 mRNA (M) and protein (P) from Hirata et al. 2002; the first 90% of the window is fitted.

clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(thisDir, '..', '..', 'src')));
addpath(fullfile(thisDir, '..', '..', 'paper', 'shared'));
dataDir = fullfile(thisDir, '..', '..', 'Hes1 Data');

%% Settings
rng(42);                  % bootstraps and SR3 restarts
dt = 0.05;  tau = 0.25;  hill_k0 = 2.7;  hill_n = 9;
t_half_mRNA = 24.1/60;  t_half_prot = 22.3/60;     % h (Hirata et al. 2002)
train_frac = 0.9;  lambda = 0.05;  T_sim = 120;  osc_frac = 0.2;
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, ...
                 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
K_check = 100;
sr3 = struct('start', [1.5 4], 'p_lb', [0.5 1], 'p_ub', [10 20]);

col_names = {'1','M','M^2','P','P^2','Hill'};
reg_col   = [6, 0];  dvar = 2;
libfun_kn = @(m, p, d, k0, n) [ones(size(m)), m, m.^2, p, p.^2, 1 ./ (1 + (max(d, 0)/k0).^n)];
labels = {'RI-SINDy', 'RI loop, LS Hill', 'Bounded SINDy', 'Hill removed', 'Ensemble-SINDy', ...
          'Nullcline-SINDy', 'SR3, K0 n search', 'SR3, K0 n fixed', 'Traditional SINDy'};
n_m = numel(labels);

%% Data
M = readmatrix(fullfile(dataDir, 'interpmRNAData.csv'));
P = readmatrix(fullfile(dataDir, 'interpHes1Data.csv'));
obs = {readmatrix(fullfile(dataDir, 'mRNAtime.csv')), readmatrix(fullfile(dataDir, 'mRNA.csv')); ...
       readmatrix(fullfile(dataDir, 'hes1time.csv')), readmatrix(fullfile(dataDir, 'hes1.csv'))};
t = linspace(0, 15, numel(M))';  X = [M, P];  N = round(train_frac * numel(t));
dXdt = [smooth_derivative(M, dt, 3, 11), smooth_derivative(P, dt, 3, 11)];

% bounds on [1, M, M^2, P, P^2]
lb = {[0, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf]};
ub = {[0, -log(2)/t_half_mRNA, 0, 0, 0], [0, inf, inf, -log(2)/t_half_prot, 0]};

%% Fit every method on the training window
% derivatives from the full series, cut to the first N rows
R = fit_all_methods(t(1:N), X(1:N,:), dXdt(1:N,:), libfun_kn, dvar, tau, hill_k0, hill_n, lb, ub, ...
                    reg_col, lambda, ri_opts, K_check, sr3, true(1, n_m));

%% Score
Xs = cell(1, n_m);  S = cell(1, n_m);  gain = nan(1, n_m);  rmse_obs = nan(n_m, 2);
for m = 1:n_m
    lib = @(a, b, d) libfun_kn(a, b, d, R.k0(m), R.n(m));
    Xs{m} = simulate(R.Xi{m}, lib, t, X, dvar, tau, dt, T_sim, R.off(m,:));
    S{m}  = score_model(Xs{m}, X, dt, osc_frac);
    if all(R.off(m,:) == 0), [~, gain(m)] = linear_mode(R.Xi{m}, lib, dvar, tau, mean(X)); end
    ts = (0:size(Xs{m},1)-1)'*dt;
    for v = 1:2
        tk = obs{v,1} <= t(end);
        rmse_obs(m,v) = sqrt(mean((interp1(ts, Xs{m}(:,v), obs{v,1}(tk)) - obs{v,2}(tk)).^2));
    end
end
Sd = score_model(X, X, dt, osc_frac);

%% Results
fprintf('Hes1: N = %d training points (of %d), every method fitted on the same rows\n', N, numel(t));
fprintf('\nTable 3: identified coefficients (mRNA eq | protein eq)\n%-18s', '');
fprintf('%9s', col_names{:});  fprintf('  |');  fprintf('%9s', col_names{:});  fprintf('\n');
for m = 1:n_m
    fprintf('%-18s', labels{m});  fprintf('%9.4f', R.Xi{m}(:,1));  fprintf('  |');  fprintf('%9.4f', R.Xi{m}(:,2));
    if m == 7, fprintf('   [found K0 = %.2f, n = %.2f]', R.k0(m), R.n(m)); end
    if ~R.ok(m), fprintf('   [did not converge]'); end
    fprintf('\n');
end

fprintf('\nTable 4: trajectory error, t = 0-%g h (interpolant); training window 0-%.1f h\n', t(end), t(N));
fprintf('%-18s %9s %9s %9s %9s %11s %11s %11s %8s\n', 'method', 'RMSE M', 'relL2 M', 'RMSE P', 'relL2 P', ...
        'RMSE M obs', 'RMSE P obs', 'relL2 sys', 'seconds');
for m = 1:n_m
    s = S{m};
    fprintf('%-18s %9.4f %9.4f %9.4f %9.4f %11.4f %11.4f %11.4f %8.2f\n', labels{m}, s.rmse(1), s.rel(1), ...
            s.rmse(2), s.rel(2), rmse_obs(m,1), rmse_obs(m,2), s.rel_sys, R.secs(m));
end
fprintf('(obs: against the measured points; relL2 sys: both variables stacked; NaN = the model diverged)\n');

fprintf('\nBehaviour of each identified model run on its own (data: period %.2f h, protein lag %.2f h)\n', Sd.period, Sd.lag);
fprintf('%-18s %9s %9s %9s %9s %10s %9s %9s\n', 'method', 'level M', 'level P', 'amp M', 'amp P', 'sustained', 'period', 'x/cycle');
for m = 1:n_m
    s = S{m};
    fprintf('%-18s %+8.0f%% %+8.0f%% %9.2f %9.2f %10d %9.2f %9.2f\n', labels{m}, 100*s.level(1), 100*s.level(2), ...
            s.amp(1), s.amp(2), s.sustained, s.period, gain(m));
end
fprintf('(level: model mean / data mean - 1 over 0-%g h; amp: model SD / data SD; x/cycle: linearized\n', t(end));
fprintf(' amplitude multiplier per cycle at the fixed point, not computed for Nullcline-SINDy)\n');

%% Figure: trajectories
show = [1 3 6 7 8 9];  vc = {[0 0.3 0.85], [0.85 0.15 0.1]};  mk = {'o', 'x'};
fig = figure('Name', 'Hes1: method comparison grid', 'Color', 'w', 'Position', [40 80 1200 820]);
tl = tiledlayout(fig, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
for q = 1:numel(show)
    m = show(q);  ax = nexttile(tl);  hold(ax, 'on');  box(ax, 'on');  h = gobjects(1, 6);
    for d = 1:2
        h(d)   = plot(ax, t, X(:,d), '-', 'Color', vc{d}, 'LineWidth', 1.5);
        h(2+d) = plot(ax, obs{d,1}, obs{d,2}, mk{d}, 'Color', 0.6*vc{d}, 'MarkerSize', 6, 'LineWidth', 1);
        w = Xs{m}(1:numel(t), d);
        if all(isfinite(w)), h(4+d) = plot(ax, t, w, '--', 'Color', vc{d}, 'LineWidth', 2);
        elseif d == 1, text(ax, 7.5, 5, 'model diverged', 'HorizontalAlignment', 'center', 'FontAngle', 'italic'); end
    end
    xline(ax, t(N), 'k:', 'LineWidth', 1.2);  xlim(ax, [0 15]);  ylim(ax, [-0.5 10]);
    title(ax, labels{m}, 'FontWeight', 'normal');
    if mod(q, 3) ~= 1, ax.YTickLabel = []; else, ylabel(ax, 'concentration'); end
    if q <= 3, ax.XTickLabel = []; else, xlabel(ax, 'time (h)'); end
    if q == 1, hl = h; end
end
lg = legend(hl, {'mRNA interpolant', 'protein interpolant', 'mRNA measured', 'protein measured', 'mRNA model', 'protein model'}, ...
            'Orientation', 'horizontal', 'NumColumns', 3, 'Box', 'off');
lg.Layout.Tile = 'south';
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);
