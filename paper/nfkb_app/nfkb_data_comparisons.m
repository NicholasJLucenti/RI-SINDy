%% NF-kB data: RI-SINDy against SINDy variants and ablations (Section 3.4)
% dx/dt = terms of [1, x, x^2, y, y^2, x*y]
% dy/dt = terms of [1, x, x^2, y, y^2, x*y] + xi_R*H(x(t - tau)),   H(u) = u^n/(K0^n + u^n)
% x is nuclear p65 and y total IkBa in two cells (TNFa, IL-1b) read from Fig 1c of Adamson et al.
% 2016. The first stimulus spike is dropped and each series is min-max scaled.
clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(thisDir, '..', '..', 'src')));
addpath(fullfile(thisDir, '..', '..', 'paper', 'shared'));
addpath(fullfile(thisDir, '..', 'utils'));
rng(1);                                    % bootstraps and SR3 restarts

%% Settings
dt        = 0.02;
tau       = 0.5;       % h; p65 -> IkBa (transcription and translation)
hill_k0   = 0.4;
hill_n    = 2;         % NF-kB binds as a dimer
t_half_y  = 0.25;      % h
t_half_x  = 0.5;       % h, at the mean IkBa level
lambda    = 0.05;
T_sim     = 40;
osc_frac  = 0.2;
drop_spike = true;
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
K_check = 100;
sr3 = struct('start', [0.4 2], 'p_lb', [0.05 1], 'p_ub', [1.5 20]);

names = {'tnf', 'il1b'};  nc = 2;
col_names = {'1','x','x^2','y','y^2','x*y','Hill'};
reg_col = [0, 7];  dvar = 1;
libfun_kn = @(x, y, d, k0, n) [ones(size(x)), x, x.^2, y, y.^2, x.*y, max(d,0).^n ./ (k0^n + max(d,0).^n)];
mlab = {'RI-SINDy','LS-Hill ablation','Bounded SINDy','Hill removed','Ensemble-SINDy','Nullcline-SINDy','SR3 (K0,n searched)','SR3 (K0,n fixed)','Traditional SINDy'};

clean = zeros(7, 1);  clean([4 7]) = 1;                 % IkBa equation {y, Hill}
D = cell(1, nc);
for c = 1:nc, D{c} = nfkb_load(fullfile(thisDir, '..', '..', 'NF-kB Data', ['nfkb_' names{c} '_raw.csv']), dt, drop_spike); end

%% Central setting: all methods
use = logical([1 1 1 1 1 1 1 1 1]);
fprintf('Central: tau %.2f h, K0 %.2f, n %d, t1/2 IkBa %.0f min, t1/2 p65 %.0f min, lambda %.2f\n', ...
        tau, hill_k0, hill_n, 60*t_half_y, 60*t_half_x, lambda);
for c = 1:nc
    t = D{c}.t;  X = D{c}.X;  dXdt = D{c}.dX;  x = X(:,1);  y = X(:,2);
    [lb, ub] = nfkb_bounds(y, t_half_x, t_half_y);
    R = fit_all_methods(t, X, dXdt, libfun_kn, dvar, tau, hill_k0, hill_n, lb, ub, reg_col, lambda, ri_opts, K_check, sr3, use);
    Sd = score_model(X, X, dt, osc_frac);
    fprintf('\n=== cell %s: data period %.2f h, IkBa lag %.2f h, window %.1f h ===\n', names{c}, Sd.period, Sd.lag, t(end));
    fprintf('%-20s %-5s %-60s %5s %4s %6s %6s %6s %6s %6s %7s\n', 'method', 'conv', 'IkBa equation', 'Hsh', 'sus', 'lvlx', 'lvly', 'ampx', 'ampy', 'per', 'x/cyc');
    for m = find(use)
        Xi = R.Xi{m};  lf = @(a, b, d) libfun_kn(a, b, d, R.k0(m), R.n(m));
        Th = lf(x + R.off(m,1), y + R.off(m,2), get_delayed(t, x, tau) + R.off(m,1));
        eq = '';  for k = 1:7, if Xi(k,2) ~= 0, eq = sprintf('%s %+.2f %s', eq, Xi(k,2), col_names{k}); end, end
        sim = simulate(Xi, lf, t, X, dvar, tau, dt, T_sim, R.off(m,:));
        s = score_model(sim, X, dt, osc_frac);
        [~, g] = linear_mode(Xi, @(a, b, d) lf(a + R.off(m,1), b + R.off(m,2), d + R.off(m,1)), dvar, tau, mean(X));
        fprintf('%-20s %-5d %-60s %5.2f %4d %+5.0f%% %+5.0f%% %6.2f %6.2f %6.2f %7.2f\n', mlab{m}, R.ok(m), eq, ...
                hill_share(Th, Xi(:,2), 7), s.sustained, 100*s.level(1), 100*s.level(2), s.amp(1), s.amp(2), s.period, g);
    end
    Xi = R.Xi{1};  eq = '';  for k = 1:7, if Xi(k,1) ~= 0, eq = sprintf('%s %+.2f %s', eq, Xi(k,1), col_names{k}); end, end
    fprintf('RI-SINDy p65 equation:%s\n', eq);
    Xi = R.Xi{3};  eq = '';  for k = 1:7, if Xi(k,1) ~= 0, eq = sprintf('%s %+.2f %s', eq, Xi(k,1), col_names{k}); end, end
    fprintf('Bounded SINDy p65 equation:%s\n', eq);
    cen{c} = R; %#ok<SAGROW>
end

%% RI-SINDy vs bounded SINDy over the assumed constants
taus = [0.25 0.5 0.75];  k0s = [0.3 0.5];  ns = [2 4];  thy = [1/6 0.25 0.5];  thx = [0.25 0.5 1];
cnt = zeros(2, 4);  tot = 0;  % rows RI / SINDy; cols sustained, {y,Hill}, Hill share >= 0.9, converged
fprintf('\nSweep: tau %s h, K0 %s, n %s, t1/2 IkBa %s min, t1/2 p65 %s min, both cells\n', mat2str(taus), mat2str(k0s), mat2str(ns), mat2str(round(60*thy)), mat2str(round(60*thx)));
for c = 1:nc
    t = D{c}.t;  X = D{c}.X;  dXdt = D{c}.dX;  x = X(:,1);  y = X(:,2);
    for a = taus, for k0 = k0s, for n = ns, for hy = thy, for hx = thx
        [lb, ub] = nfkb_bounds(y, hx, hy);
        R = fit_all_methods(t, X, dXdt, libfun_kn, dvar, a, k0, n, lb, ub, reg_col, lambda, ri_opts, K_check, sr3, logical([1 0 1 0 0 0 0 0 0]));
        lf = @(p, q, d) libfun_kn(p, q, d, k0, n);  Th = lf(x, y, get_delayed(t, x, a));  tot = tot + 1;
        for j = 1:2
            m = [1 3];  Xi = R.Xi{m(j)};
            sim = simulate(Xi, lf, t, X, dvar, a, dt, T_sim, [0 0]);  s = score_model(sim, X, dt, osc_frac);
            cnt(j,:) = cnt(j,:) + [s.sustained, isequal(Xi(:,2) ~= 0, clean ~= 0), hill_share(Th, Xi(:,2), 7) >= 0.9, R.ok(m(j))];
        end
    end, end, end, end, end
end
fprintf('%-15s %12s %14s %16s %10s\n', '', 'sustained', 'clean {y,H}', 'Hill share>=0.9', 'converged');
lab2 = {'RI-SINDy', 'Bounded SINDy'};
for j = 1:2, fprintf('%-15s %8d/%d %10d/%d %12d/%d %8d/%d\n', lab2{j}, cnt(j,1), tot, cnt(j,2), tot, cnt(j,3), tot, cnt(j,4), tot); end

%% Nine methods over the prior grid (108 fits per method)
g_k0 = [0.3 0.5];  g_n = [2 4 6];  g_hy = [1/6 0.25 0.5];  g_hx = [0.25 0.5 1];
nM = numel(mlab);  G = struct('ok', [], 'exact', [], 'sust', [], 'ampx', [], 'share', []);
for c = 1:nc
    t = D{c}.t;  X = D{c}.X;  dXdt = D{c}.dX;  x = X(:,1);  y = X(:,2);
    for k0 = g_k0, for n = g_n, for hy = g_hy, for hx = g_hx
        [lb, ub] = nfkb_bounds(y, hx, hy);
        R = fit_all_methods(t, X, dXdt, libfun_kn, dvar, tau, k0, n, lb, ub, reg_col, lambda, ri_opts, K_check, sr3, true(1, nM));
        row = nan(5, nM);
        for m = 1:nM
            row(1,m) = R.ok(m);  if ~R.ok(m), row(2:3,m) = 0; continue; end
            lf = @(p, q, d) libfun_kn(p, q, d, R.k0(m), R.n(m));
            Th = lf(x + R.off(m,1), y + R.off(m,2), get_delayed(t, x, tau) + R.off(m,1));
            s = score_model(simulate(R.Xi{m}, lf, t, X, dvar, tau, dt, T_sim, R.off(m,:)), X, dt, osc_frac);
            row(:,m) = [1; isequal(R.Xi{m}(:,2) ~= 0, clean ~= 0); s.sustained; s.amp(1); hill_share(Th, R.Xi{m}(:,2), 7)];
        end
        G.ok(end+1,:) = row(1,:);  G.exact(end+1,:) = row(2,:);  G.sust(end+1,:) = row(3,:);
        G.ampx(end+1,:) = row(4,:);  G.share(end+1,:) = row(5,:);
    end, end, end, end
    fprintf('nine-method grid, cell %s done\n', names{c});
end
nG = size(G.ok, 1);
fprintf('\nNine methods over the prior grid (%d fits each: 2 cells x K0 x n x two half-life priors, tau %.2f h)\n', nG, tau);
fprintf('%-20s %10s %12s %12s %14s %12s\n', 'method', 'converged', 'IkBa={y,H}', 'sustained', 'amp ratio p65', 'Hill share');
for m = 1:nM
    fprintf('%-20s %6d/%d %8.0f%% %11.0f%% %14.2f %12.2f\n', mlab{m}, sum(G.ok(:,m)), nG, 100*mean(G.exact(:,m)), 100*mean(G.sust(:,m)), ...
            mean(G.ampx(:,m), 'omitnan'), mean(G.share(:,m), 'omitnan'));
end

%% Figure: data and the central RI-SINDy and bounded SINDy models
fig = figure('Color', 'w', 'Position', [80 80 1200 820]);
tl = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ttl = {'TNF\alpha', 'IL-1\beta'};  mlab2 = {'RI-SINDy', 'Bounded SINDy'};
for c = 1:nc
    t = D{c}.t;  X = D{c}.X;
    for j = 1:2
        m = [1 3];  sim = simulate(cen{c}.Xi{m(j)}, @(p, q, d) libfun_kn(p, q, d, hill_k0, hill_n), t, X, dvar, tau, dt, T_sim, [0 0]);
        ax = nexttile(tl);  hold(ax, 'on');  box(ax, 'on');
        if j == 1                                  % RI-SINDy: 90% Monte Carlo band
            lf = @(p, q, d) libfun_kn(p, q, d, hill_k0, hill_n);  [lb, ub] = nfkb_bounds(X(:,2), t_half_x, t_half_y);
            [~, Vr] = fit_risindy(lf(X(:,1), X(:,2), get_delayed(t, X(:,1), tau)), D{c}.dX, lb, ub, reg_col, 'drift', ri_opts, 0);
            nS = round(24/dt) + 1;  tb = (0:nS-1)'*dt;  XiR = cen{c}.Xi{1};
            [lo, hi] = mc_uq_propagate(@(Xs) first_rows(simulate(Xs, lf, t, X, dvar, tau, dt, 24, [0 0]), nS), XiR, Vr .* (XiR ~= 0), 100, 42 + c);
            hb = [fill(ax, [tb; flipud(tb)], [hi(:,1); flipud(lo(:,1))], [0.1 0.6 0.2], 'FaceAlpha', 0.2, 'EdgeColor', 'none'), ...
                  fill(ax, [tb; flipud(tb)], [hi(:,2); flipud(lo(:,2))], [0.8 0.2 0.6], 'FaceAlpha', 0.2, 'EdgeColor', 'none')];
        end
        h = plot(ax, t, X(:,1), '-', t, X(:,2), '-', 'LineWidth', 1.8);  h(1).Color = [0.1 0.6 0.2];  h(2).Color = [0.8 0.2 0.6];
        ts = (0:size(sim,1)-1)'*dt;
        g = plot(ax, ts, sim(:,1), '--', ts, sim(:,2), '--', 'LineWidth', 1.8);  g(1).Color = [0.1 0.6 0.2];  g(2).Color = [0.8 0.2 0.6];
        xlim(ax, [0 24]);  ylim(ax, [0 1.2]);  xticks(ax, 0:6:24);
        title(ax, sprintf('%s, %s', ttl{c}, mlab2{j}), 'FontWeight', 'normal');
        if j == 2, ax.YTickLabel = []; else, ylabel(ax, 'normalized level'); end
        if c == 1, ax.XTickLabel = []; else, xlabel(ax, 'time (h)'); end
    end
end
lg = legend([h; g; hb'], {'p65 data', 'I\kappaB\alpha data', 'p65 model', 'I\kappaB\alpha model', 'p65 90% band', 'I\kappaB\alpha 90% band'}, ...
            'Orientation', 'horizontal', 'NumColumns', 3, 'Box', 'off');
lg.Layout.Tile = 'south';
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);

%% Figure: nine methods over the prior grid
lab9 = {'RI-SINDy', 'RI loop, LS Hill', 'Bounded SINDy', 'Hill removed', 'Ensemble-SINDy', ...
        'Nullcline-SINDy', 'SR3, K0 n search', 'SR3, K0 n fixed', 'Traditional SINDy'};
fig = figure('Color', 'w', 'Position', [60 60 1200 900]);
tl = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
panels = {100*mean(G.exact, 1),             'fits with I\kappaB\alpha eq = \{y, Hill\} (%)', [0 100];
          100*mean(G.sust, 1),              'fits with sustained oscillation (%)',          [0 100];
          mean(G.ampx, 1, 'omitnan'),       'p65 amplitude ratio',                          [0 1.2];
          mean(G.share, 1, 'omitnan'),      'Hill share of I\kappaB\alpha production',      [0 1]};
for q = 1:4
    ax = nexttile(tl);
    barh(ax, panels{q,1}, 'FaceColor', [0.3 0.45 0.7]);
    set(ax, 'YDir', 'reverse', 'YTick', 1:nM, 'YTickLabel', lab9);
    if mod(q, 2) == 0, ax.YTickLabel = []; end
    xlim(ax, panels{q,3});  xlabel(ax, panels{q,2});  box(ax, 'on');
end
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);
