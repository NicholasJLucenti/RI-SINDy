%% p53-Mdm2 data: RI-SINDy against SINDy variants and ablations, per cell
% dx/dt = terms of [1, x, x^2, y, y^2, x*y]
% dy/dt = terms of [1, x, x^2, y, y^2, x*y] + xi_R*H(x(t - tau)),   H(u) = u^n/(K0^n + u^n)
% Methods 1-8 share the library and bounds; the Hill term is never thresholded in the Mdm2 equation.

clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(thisDir, '..', '..', 'src')));
addpath(fullfile(thisDir, '..', '..', 'paper', 'shared'));
dataDir = fullfile(thisDir, '..', '..', 'p53 Data');

%% Settings
rng(42);                % bootstraps and SR3 restarts
n_cells = 6;  dt = 0.05;  sg_window = 7;
tau = 1.0;  hill_k0 = 0.4;  hill_n = 4;
t_half_mdm2 = 0.5;  t_half_p53 = 0.5;  lambda = 0.05;
T_sim = 120;  osc_frac = 0.2;
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, ...
                 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
K_check = 100;
sr3 = struct('start', [0.5 2], 'p_lb', [0.05 1], 'p_ub', [1 10]);

col_names = {'1','x','x^2','y','y^2','x*y','Hill'};
reg_col   = [0, 7];
libfun_kn = @(x, y, d, k0, n) [ones(size(x)), x, x.^2, y, y.^2, x.*y, max(d,0).^n ./ (k0^n + max(d,0).^n)];
dvar      = 1;
target    = logical([0 0 0 1 0 0 1]);    % Mdm2 equation {y, Hill}

labels = {'RI-SINDy', 'RI loop, LS Hill', 'Bounded SINDy', 'Hill removed', 'Ensemble-SINDy', ...
          'Nullcline-SINDy', 'SR3, K0 n search', 'SR3, K0 n fixed', 'Traditional SINDy'};
n_m = numel(labels);
ok = false(n_cells, n_m);  exact = false(n_cells, n_m);  share = nan(n_cells, n_m);
sust = false(n_cells, n_m);  gain = nan(n_cells, n_m);  secs = zeros(n_cells, n_m);
ampx = nan(n_cells, n_m);  ampy = ampx;  lvlx = ampx;  lvly = ampx;  rmx = ampx;  rmy = ampx;
Xi_store = zeros(7, 2, n_cells, n_m);  k0_store = nan(n_cells, n_m);  n_store = k0_store;

for c = 1:n_cells
    A = readmatrix(fullfile(dataDir, sprintf('p53_cell%d.csv', c)));
    t = (0:dt:A(end,1))';
    x = max(interp1(A(:,1), sgolayfilt(A(:,2), 3, sg_window), t, 'spline'), 0);
    y = max(interp1(A(:,1), sgolayfilt(A(:,3), 3, sg_window), t, 'spline'), 0);
    X = [x, y];
    dXdt = [smooth_derivative(x, dt, 3, 11), smooth_derivative(y, dt, 3, 11)];

    % bounds on [1, x, x^2, y, y^2, x*y]
    lb = {[0, -inf, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf, -inf]};
    ub = {[inf, 0, 0, 0, 0, -log(2)/(t_half_p53*mean(y))], [0, inf, inf, -log(2)/t_half_mdm2, 0, 0]};

    R = fit_all_methods(t, X, dXdt, libfun_kn, dvar, tau, hill_k0, hill_n, lb, ub, reg_col, ...
                        lambda, ri_opts, K_check, sr3, true(1, n_m));
    for m = 1:n_m
        ok(c,m) = R.ok(m);  secs(c,m) = R.secs(m);
        Xi = R.Xi{m};  Xi_store(:,:,c,m) = Xi;  k0_store(c,m) = R.k0(m);  n_store(c,m) = R.n(m);
        if ~ok(c,m), continue; end
        lib = @(a, b, d) libfun_kn(a, b, d, R.k0(m), R.n(m));
        Th  = lib(x + R.off(m,1), y + R.off(m,2), get_delayed(t, x, tau) + R.off(m,dvar));
        exact(c,m) = isequal(Xi(:,2)' ~= 0, target);
        share(c,m) = hill_share(Th, Xi(:,2), 7);
        Xs = simulate(Xi, lib, t, X, dvar, tau, dt, T_sim, R.off(m,:));
        s  = score_model(Xs, X, dt, osc_frac);
        sust(c,m) = s.sustained;  ampx(c,m) = s.amp(1);  ampy(c,m) = s.amp(2);
        lvlx(c,m) = s.level(1);  lvly(c,m) = s.level(2);  rmx(c,m) = s.rmse(1);  rmy(c,m) = s.rmse(2);
        if all(R.off(m,:) == 0), [~, gain(c,m)] = linear_mode(Xi, lib, dvar, tau, mean(X)); end
    end
    fprintf('cell %d done\n', c);
end

%% Results
fprintf('\nIdentified Mdm2 equation, d(Mdm2)/dt, per cell\n');
for m = 1:n_m
    fprintf('\n%s\n', labels{m});
    for c = 1:n_cells
        if ~ok(c,m), fprintf('  cell %d: did not converge\n', c); continue; end
        terms = '';
        for k = 1:7
            if Xi_store(k,2,c,m) ~= 0, terms = sprintf('%s %+.2f*%s', terms, Xi_store(k,2,c,m), col_names{k}); end
        end
        extra = '';
        if m == 7, extra = sprintf('   [found K0 = %.2f, n = %.1f]', k0_store(c,m), n_store(c,m)); end
        fprintf('  cell %d:%s%s\n', c, terms, extra);
    end
end

ms  = @(v) sprintf('%.2f+/-%.2f', mean(v, 'omitnan'), std(v, 'omitnan'));
cnt = @(M) arrayfun(@(m) sprintf('%d/%d', sum(M(:,m)), n_cells), 1:n_m, 'UniformOutput', false);
avg = @(M) arrayfun(@(m) ms(M(ok(:,m),m)), 1:n_m, 'UniformOutput', false);
fprintf('\n%-32s', '');  fprintf('%-18s', labels{:});  fprintf('\n');
row = @(name, v) fprintf(['%-32s' repmat('%-18s', 1, n_m) '\n'], name, v{:});
row('Fits converged',                    cnt(ok));
row('Mdm2 eq is exactly {y, Hill}',      cnt(exact));
row('Hill share of Mdm2 production',     avg(share));
row('Cells with sustained oscillation',  cnt(sust));
row('Amplitude multiplier per cycle',    avg(gain));
row('Amplitude ratio p53',               avg(ampx));
row('Amplitude ratio Mdm2',              avg(ampy));
row('|Mean level error| p53',            avg(abs(lvlx)));
row('|Mean level error| Mdm2',           avg(abs(lvly)));
row('Pointwise RMSE p53',                avg(rmx));
row('Pointwise RMSE Mdm2',               avg(rmy));
row('Seconds per cell',                  arrayfun(@(m) sprintf('%.2f', mean(secs(:,m))), 1:n_m, 'UniformOutput', false));
fprintf('(amplitude multiplier: linearized model at its fixed point; not computed for Nullcline-SINDy, whose model lives on offset coordinates)\n');

%% Figure
fig = figure('Color', 'w', 'Position', [60 60 1200 900]);
tl = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
panels = {sum(exact, 1),                              'cells with Mdm2 eq = \{y, Hill\}', [0 n_cells];
          sum(sust, 1),                               'cells with sustained oscillation', [0 n_cells];
          arrayfun(@(m) mean(ampx(ok(:,m),m), 'omitnan'), 1:n_m), 'p53 amplitude ratio', [0 1];
          arrayfun(@(m) mean(share(ok(:,m),m), 'omitnan'), 1:n_m), 'Hill share of Mdm2 production', [0 1]};
for q = 1:4
    ax = nexttile(tl);
    barh(ax, panels{q,1}, 'FaceColor', [0.3 0.45 0.7]);
    set(ax, 'YDir', 'reverse', 'YTick', 1:n_m, 'YTickLabel', labels);
    if mod(q, 2) == 0, ax.YTickLabel = []; end
    xlim(ax, panels{q,3});  xlabel(ax, panels{q,2});  box(ax, 'on');
end
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);
