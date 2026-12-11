%% Hes1 data: RI-SINDy fit (Tables 3-4, Fig S1)
% dM/dt = terms of [1, M, M^2, P, P^2] + xi_R*H(P(t - tau)),   H(u) = 1/(1 + (u/K0)^n)
% dP/dt = terms of [1, M, M^2, P, P^2]
% xi_R is set by the drift balance, xi_R = -D_B/D_R (Eq. 25), with xi_R >= 0.
% Data from Hirata et al. 2002; measurements end near 12 h (mRNA) and 8.3 h (protein).

clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(thisDir, '..', '..', 'src')));
addpath(fullfile(thisDir, '..', '..', 'paper', 'shared'));
addpath(genpath(fullfile(thisDir, '..', 'utils')));
dataDir = fullfile(thisDir, '..', '..', 'Hes1 Data');

%% Settings
rng(42);                  % Monte Carlo draws
dt          = 0.05;
tau         = 0.25;       % h; delay of the protein -> mRNA repression
hill_k0     = 2.7;
hill_n      = 9;
t_half_mRNA = 24.1/60;    % h (Hirata et al. 2002)
t_half_prot = 22.3/60;    % h (Hirata et al. 2002)
train_frac  = 0.9;        % first 90% fitted, the rest held out
lambda      = 0.05;       % |xi| below this counts as zero
T_sim       = 120;
osc_frac    = 0.2;        % sustained: late SD > osc_frac x data SD
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, ...
                 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
K_check = 100;            % converged if xi_R moves < 1% from K = 60 to 100

col_names = {'1','M','M^2','P','P^2','Hill'};
reg_col   = [6, 0];
dvar      = 2;
hill      = @(d) 1 ./ (1 + (max(d, 0)/hill_k0).^hill_n);
libfun    = @(m, p, d) [ones(size(m)), m, m.^2, p, p.^2, hill(d)];

%% Data, library, derivatives
M = readmatrix(fullfile(dataDir, 'interpmRNAData.csv'));
P = readmatrix(fullfile(dataDir, 'interpHes1Data.csv'));
obs = {readmatrix(fullfile(dataDir, 'mRNAtime.csv')), readmatrix(fullfile(dataDir, 'mRNA.csv')); ...
       readmatrix(fullfile(dataDir, 'hes1time.csv')), readmatrix(fullfile(dataDir, 'hes1.csv'))};
t = linspace(0, 15, numel(M))';  X = [M, P];
N = round(train_frac * numel(t));
dXdt  = [smooth_derivative(M, dt, 3, 11), smooth_derivative(P, dt, 3, 11)];
Theta = libfun(M, P, get_delayed(t, P, tau));
Th_tr = Theta(1:N,:);  dX_tr = dXdt(1:N,:);
fprintf('Hes1 RI-SINDy: N = %d training points (of %d), dt = %.3f h\n', N, numel(t), dt);

%% Bounds on [1, M, M^2, P, P^2]
% mRNA: no constant, the Hill term is the only production, M decays at least at the mRNA half-life
% protein: no constant, M, M^2 >= 0 (translation), P decays at least at the protein half-life
lb = {[0, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf]};
ub = {[0, -log(2)/t_half_mRNA, 0, 0, 0], [0, inf, inf, -log(2)/t_half_prot, 0]};

%% Fit
tic;
[Xi, Xi_var, ok] = fit_risindy(Th_tr, dX_tr, lb, ub, reg_col, 'drift', ri_opts, K_check);
t_fit = toc;
xiR_raw = -mean(Th_tr(:,1:5) * Xi(1:5,1)) / mean(Th_tr(:,6));     % before the sign bound
Xi(abs(Xi) < lambda) = 0;
sd = sqrt(Xi_var) .* (Xi ~= 0);

%% Results: RI-SINDy coefficients
fprintf('\nStopping rule: K_max = %d; converged if xi_R changes by < 1%% between K = %d and %d: %s (%.2f s)\n', ...
        ri_opts.n_iter, ri_opts.n_iter, K_check, mat2str(ok), t_fit);
fprintf('Settings: tau = %.2f h, K0 = %.1f, n = %d, half-lives %.1f / %.1f min, lambda = %.2f, eta = %.1f, prior %s\n', ...
        tau, hill_k0, hill_n, 60*t_half_mRNA, 60*t_half_prot, lambda, ri_opts.eta_pin, ri_opts.prior);
fprintf('\nTable 3, RI-SINDy (coefficient [95%% credible interval], physical units)\n');
fprintf('%-6s %32s %32s\n', 'term', 'mRNA', 'protein');
for k = 1:6
    s = cell(1, 2);
    for v = 1:2
        if Xi(k,v) == 0, s{v} = '0';
        else, s{v} = sprintf('%+.4f [%+.3f, %+.3f]', Xi(k,v), Xi(k,v) - 1.96*sd(k,v), Xi(k,v) + 1.96*sd(k,v)); end
    end
    fprintf('%-6s %32s %32s\n', col_names{k}, s{:});
end
fprintf('\nSign of xi_R before the bound xi_R >= 0: %.3f (bound active: %d)\n', xiR_raw, xiR_raw < 0);
ThN = Th_tr ./ vecnorm(Th_tr);
fprintf('Condition number of the unit-norm library: without Hill %.1f, with Hill %.1f (ratio %.2f)\n', ...
        cond(ThN(:,1:5)), cond(ThN), cond(ThN)/cond(ThN(:,1:5)));
fprintf('  (without the constant column: %.1f and %.1f)\n', cond(ThN(:,2:5)), cond(ThN(:,2:6)));

%% Trajectory error and behaviour
Xs = simulate(Xi, libfun, t, X, dvar, tau, dt, T_sim, [0 0]);
s  = score_model(Xs, X, dt, osc_frac);   sd0 = score_model(X, X, dt, osc_frac);
[mode_T, mode_g] = linear_mode(Xi, libfun, dvar, tau, mean(X));
ts = (0:size(Xs,1)-1)'*dt;
rmse_obs = zeros(1, 2);
for v = 1:2
    tk = obs{v,1} <= t(end);
    rmse_obs(v) = sqrt(mean((interp1(ts, Xs(:,v), obs{v,1}(tk)) - obs{v,2}(tk)).^2));
end
fprintf('\nTable 4, RI-SINDy (t = 0-%g h, against the interpolant)\n', t(end));
fprintf('  mRNA     RMSE = %.4f   Rel. L2 = %.4f   (RMSE vs measurements %.4f)\n', s.rmse(1), s.rel(1), rmse_obs(1));
fprintf('  Protein  RMSE = %.4f   Rel. L2 = %.4f   (RMSE vs measurements %.4f)\n', s.rmse(2), s.rel(2), rmse_obs(2));
fprintf('  System-wide rel. L2 (both variables stacked) = %.4f\n', s.rel_sys);
fprintf('\nFree-running model: mean level %+.0f%% / %+.0f%%, amplitude ratio %.2f / %.2f (mRNA / protein)\n', ...
        100*s.level(1), 100*s.level(2), s.amp(1), s.amp(2));
fprintf('  sustained = %d, period %.2f h (data %.2f h), protein lag %.2f h (data %.2f h)\n', ...
        s.sustained, s.period, sd0.period, s.lag, sd0.lag);
fprintf('  linearized mode: period %.2f h, amplitude x %.2f per cycle\n', mode_T, mode_g);

%% Figure: library correlation
plot_collinearity_heatmap(Th_tr(:,2:end), col_names(2:end), 'hes1');
set(gcf, 'Position', [80 200 640 560]);  title(gca, '');
set(findall(gcf, '-property', 'FontSize'), 'FontSize', 18);

%% Figure: trajectories with 90% Monte Carlo band
draw_fn = @(Xi_s) win(simulate(Xi_s, libfun, t, X, dvar, tau, dt, t(end), [0 0]), numel(t));
[lo, hi] = mc_uq_propagate(draw_fn, Xi, Xi_var .* (Xi ~= 0), 100);
cM = [0.1 0.6 0.2];  cP = [0.8 0.2 0.6];
fig = figure('Color', 'w', 'Position', [80 200 1200 600]);
ax = nexttile(tiledlayout(fig, 1, 1, 'Padding', 'compact'));  hold(ax, 'on');  box(ax, 'on');
fill(ax, [0, t(N), t(N), 0], [-2, -2, 10, 10], [0.85 0.85 0.85], 'FaceAlpha', 0.5, 'EdgeColor', 'none', 'HandleVisibility', 'off');
hb = [fill(ax, [t; flipud(t)], [hi(:,1); flipud(lo(:,1))], cM, 'FaceAlpha', 0.2, 'EdgeColor', 'none'), ...
      fill(ax, [t; flipud(t)], [hi(:,2); flipud(lo(:,2))], cP, 'FaceAlpha', 0.2, 'EdgeColor', 'none')];
hd = plot(ax, t, M, '-', t, P, '-', 'LineWidth', 1.8);  hd(1).Color = cM;  hd(2).Color = cP;
hm = plot(ax, t, Xs(1:numel(t),1), '--', t, Xs(1:numel(t),2), '--', 'LineWidth', 1.8);  hm(1).Color = cM;  hm(2).Color = cP;
ho = [plot(ax, obs{1,1}, obs{1,2}, 'o', 'Color', cM, 'MarkerSize', 7, 'LineWidth', 1.2), ...
      plot(ax, obs{2,1}, obs{2,2}, 'x', 'Color', cP, 'MarkerSize', 8, 'LineWidth', 1.2)];
xlim(ax, [0 15]);  ylim(ax, [-1 10]);  xticks(ax, 0:3:15);
xlabel(ax, 'time (h)');  ylabel(ax, 'concentration');
lg = legend([hd; hm; ho'; hb'], {'mRNA data', 'protein data', 'mRNA model', 'protein model', 'mRNA measured', ...
            'protein measured', 'mRNA 90% band', 'protein 90% band'}, 'Orientation', 'horizontal', 'NumColumns', 4, 'Box', 'off');
lg.Layout.Tile = 'south';
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);

%% Figure: convergence of xi_R
iters = [1:10, 12:3:30, 35:5:K_check];  tr = zeros(size(iters));  nact = tr;
for k = 1:numel(iters)
    o = ri_opts;  o.n_iter = iters(k);
    Xk = fit_risindy(Th_tr, dX_tr, lb, ub, reg_col, 'drift', o, 0);
    tr(k) = Xk(6,1);  nact(k) = nnz(abs(Xk) >= lambda);
end
fig = figure('Color', 'w', 'Position', [80 200 1200 500]);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ax = nexttile(tl);
semilogy(ax, iters, abs(tr - tr(end)) / abs(tr(end)) + 1e-8, 'b-', 'LineWidth', 1.8);  hold(ax, 'on');
xline(ax, ri_opts.n_iter, 'k--', 'LineWidth', 1.5);  yline(ax, 0.01, 'k:', 'LineWidth', 1.5);  box(ax, 'on');
xlabel(ax, 'iteration K');  ylabel(ax, 'relative change in \xi_R');
ax = nexttile(tl);
plot(ax, iters, nact, 'k-', 'LineWidth', 1.8);  xline(ax, ri_opts.n_iter, 'k--', 'LineWidth', 1.5);  box(ax, 'on');
ylim(ax, [0, max(nact) + 1]);  yticks(ax, 0:max(nact) + 1);
xlabel(ax, 'iteration K');  ylabel(ax, 'active terms');
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);

%% Local functions
function Y = win(X, n)
    Y = X(1:n, :);
end
