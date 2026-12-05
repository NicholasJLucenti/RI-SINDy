%% =========================================================================
%  NF-kB p65 / IkBa single-cell oscillations -- RI-SINDy vs baselines
%
%  Data: two C9L SK-N-AS cells (IkBa-eGFP BAC + p65-mCherry), continuous
%  TNFa or IL-1b (10 ng/ml), read from the vector paths of Fig 1c of
%  Adamson et al. (2016) Nat Commun 7:12057 (CC BY 4.0); ~5.5 min sampling,
%  0-800 min. x = p65 nuclear/total ratio, y = total IkBa-eGFP.
%  Each species min-max normalized per cell over the fitted window (as the
%  p53 data). The first stimulus spike is dropped (fit starts at the first
%  p65 trough) so IKK activity is roughly constant over the window.
%
%  Model class (same as p53-Mdm2; Monk 2003 delayed negative feedback):
%      dx/dt = terms of [1, x, x^2, y, y^2, x*y]      (import; IkBa-driven export x*y)
%      dy/dt = terms of [1, x, x^2, y, y^2, x*y] + xi_R * Hill(x(t - tau))
%  Data: 'NF-kB Data/' (see its README). Sensitivity sweep: nfkb_data_sensitivity.m.
%  Figures: (1) data and the central RI-SINDy / bounded SINDy models (layout of
%  the p53 Fig 6; RI-SINDy with a 90% Monte Carlo band from its coefficient posterior); (2) nine methods over the prior grid (layout of the p53 Fig 8).
%  The ALGORITHM BLOCK at the bottom is the shared Hes1/p53 block
%  (master scratch/algorithm_block.m, synced with scratch/sync_block.py).
% =========================================================================
clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(thisDir, '..', '..', 'src')));
addpath(fullfile(thisDir, '..', 'utils'));     % Monte Carlo band
rng(1);                                    % Ensemble-SINDy bootstrap, SR3 restarts

%% --- SETTINGS (central) ----------------------------------------------------
dt        = 0.02;      % h; interpolation grid
tau       = 0.5;       % h; delay p65 -> IkBa protein (transcription + translation)
hill_k0   = 0.4;       % normalized units
hill_n    = 2;         % NF-kB dimer binding to the IkBa promoter
t_half_y  = 0.25;      % h; IkBa half-life prior under sustained IKK activity
t_half_x  = 0.5;       % h; p65 nuclear residence half-time at the mean IkBa level
lambda    = 0.05;
T_sim     = 40;        % h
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

clean = zeros(7, 1);  clean([4 7]) = 1;                 % target IkBa equation {y, Hill}
D = cell(1, nc);
for c = 1:nc, D{c} = prep(fullfile(thisDir, '..', '..', 'NF-kB Data', ['nfkb_' names{c} '_raw.csv']), dt, drop_spike); end

%% --- CENTRAL SETTING: all methods --------------------------------------------
use = logical([1 1 1 1 1 1 1 1 1]);
fprintf('Central: tau %.2f h, K0 %.2f, n %d, t1/2 IkBa %.0f min, t1/2 p65 %.0f min, lambda %.2f\n', ...
        tau, hill_k0, hill_n, 60*t_half_y, 60*t_half_x, lambda);
for c = 1:nc
    t = D{c}.t;  X = D{c}.X;  dXdt = D{c}.dX;  x = X(:,1);  y = X(:,2);
    [lb, ub] = bounds_for(y, t_half_x, t_half_y);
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

%% --- SENSITIVITY: RI-SINDy vs bounded SINDy over the assumed constants ------
taus = [0.25 0.5 0.75];  k0s = [0.3 0.5];  ns = [2 4];  thy = [1/6 0.25 0.5];  thx = [0.25 0.5 1];
cnt = zeros(2, 4);  tot = 0;  % rows RI / SINDy; cols sustained, clean {y,Hill}, Hill share >= 0.9, converged
fprintf('\nSweep: tau %s h, K0 %s, n %s, t1/2 IkBa %s min, t1/2 p65 %s min, both cells\n', mat2str(taus), mat2str(k0s), mat2str(ns), mat2str(round(60*thy)), mat2str(round(60*thx)));
for c = 1:nc
    t = D{c}.t;  X = D{c}.X;  dXdt = D{c}.dX;  x = X(:,1);  y = X(:,2);
    for a = taus, for k0 = k0s, for n = ns, for hy = thy, for hx = thx
        [lb, ub] = bounds_for(y, hx, hy);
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

%% --- NINE METHODS OVER THE PRIOR GRID (as p53_method_comparison.m, Fig 8) -----
% Both cells x K0 {0.3, 0.5} x n {2, 4, 6} x IkBa half-life {10, 15, 30} min x p65 half-time
% {15, 30, 60} min at tau = 0.5 h: 108 fits per method. Two cells are too few to score
% per cell, so every quantity is over these fits.
g_k0 = [0.3 0.5];  g_n = [2 4 6];  g_hy = [1/6 0.25 0.5];  g_hx = [0.25 0.5 1];
nM = numel(mlab);  G = struct('ok', [], 'exact', [], 'sust', [], 'ampx', [], 'share', []);
for c = 1:nc
    t = D{c}.t;  X = D{c}.X;  dXdt = D{c}.dX;  x = X(:,1);  y = X(:,2);
    for k0 = g_k0, for n = g_n, for hy = g_hy, for hx = g_hx
        [lb, ub] = bounds_for(y, hx, hy);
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

%% --- FIGURE (1): data and the central RI-SINDy / bounded SINDy models (as Fig 6) --
fig = figure('Color', 'w', 'Position', [80 80 1200 820]);
tl = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ttl = {'TNF\alpha', 'IL-1\beta'};  mlab2 = {'RI-SINDy', 'Bounded SINDy'};
for c = 1:nc
    t = D{c}.t;  X = D{c}.X;
    for j = 1:2
        m = [1 3];  sim = simulate(cen{c}.Xi{m(j)}, @(p, q, d) libfun_kn(p, q, d, hill_k0, hill_n), t, X, dvar, tau, dt, T_sim, [0 0]);
        ax = nexttile(tl);  hold(ax, 'on');  box(ax, 'on');
        if j == 1                                  % RI-SINDy: 90% band, 100 posterior draws (diagonal, as Hes1 Fig 4c)
            lf = @(p, q, d) libfun_kn(p, q, d, hill_k0, hill_n);  [lb, ub] = bounds_for(X(:,2), t_half_x, t_half_y);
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

%% --- FIGURE (2): nine methods over the prior grid (as Fig 8) ----------------
lab9 = {'RI-SINDy', 'RI loop, LS Hill', 'Bounded SINDy', 'Hill removed', 'Ensemble-SINDy', ...
        'Nullcline-SINDy', 'SR3, K0 n search', 'SR3, K0 n fixed', 'Traditional SINDy'};
fig = figure('Color', 'w', 'Position', [60 60 1200 900]);
tl = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
panels = {100*mean(G.exact, 1),             'fits with I\kappaB\alpha eq = \{y, Hill\} (%)', [0 100];
          100*mean(G.sust, 1),              'fits with sustained oscillation (%)',          [0 100];
          mean(G.ampx, 1, 'omitnan'),       'p65 amplitude ratio',                          [0 1.2];
          mean(G.share, 1, 'omitnan'),      'Hill share of I\kappaB\alpha production',      [0 1]};
for q = 1:4                                      % method names on the left column only
    ax = nexttile(tl);
    barh(ax, panels{q,1}, 'FaceColor', [0.3 0.45 0.7]);
    set(ax, 'YDir', 'reverse', 'YTick', 1:nM, 'YTickLabel', lab9);
    if mod(q, 2) == 0, ax.YTickLabel = []; end
    xlim(ax, panels{q,3});  xlabel(ax, panels{q,2});  box(ax, 'on');
end
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);

%% =========================================================================
function Dc = prep(fn, dt, drop_spike)
    T = readtable(fn, 'TextType', 'string');
    r = T(T.species == "p65_NT", :);  g = T(T.species == "IkBa_pct", :);
    tm = (0:5:795)';                                         % uniform 5-min grid (imaging ~5.5 min)
    x = interp1(r.time_min, r.value, tm, 'linear', 'extrap');  y = interp1(g.time_min, g.value, tm, 'linear', 'extrap') / 100;
    if drop_spike                                            % start at the first p65 trough after the first peak
        [~, ip] = max(x(tm < 100));  [~, it] = min(x(ip:ip+30));  i0 = ip + it - 1;
        tm = tm(i0:end) - tm(i0);  x = x(i0:end);  y = y(i0:end);
    end
    x = sgolayfilt(x, 3, 7);  y = sgolayfilt(y, 3, 7);
    x = (x - min(x)) / (max(x) - min(x));  y = (y - min(y)) / (max(y) - min(y));
    th = tm / 60;  t = (0:dt:th(end))';
    Dc.t = t;  Dc.X = max([interp1(th, x, t, 'spline'), interp1(th, y, t, 'spline')], 0);
    Dc.dX = [smooth_derivative(Dc.X(:,1), dt, 3, 11), smooth_derivative(Dc.X(:,2), dt, 3, 11)];
end

function Y = first_rows(X, n)
    Y = X(1:n, :);
end

function [lb, ub] = bounds_for(y, t_half_x, t_half_y)
    % same structure as p53: p65 eq constant >= 0 (import), others <= 0, x*y at least the
    % export half-time at mean IkBa; IkBa eq no constant, x, x^2 >= 0, y at least the IkBa
    % half-life, y^2, x*y <= 0
    lb = {[0, -inf, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf, -inf]};
    ub = {[inf, 0, 0, 0, 0, -log(2)/(t_half_x*mean(y))], [0, inf, inf, -log(2)/t_half_y, 0, 0]};
end

%% =========================================================================
%  ALGORITHM BLOCK (identical in every Hes1 and p53 script)
%% =========================================================================
function R = fit_all_methods(t, X, dXdt, libfun_kn, dvar, tau, k0, n, lb, ub, reg_col, lambda, ri_opts, K_check, sr3, use)
    % Fits the nine methods listed in the comparison scripts. lb{v}, ub{v}:
    % physical bounds on every column except the Hill column, which is the
    % last column and active in the equation with reg_col > 0.
    Theta = libfun_kn(X(:,1), X(:,2), get_delayed(t, X(:,dvar), tau), k0, n);
    p = size(Theta, 2);  nv = size(dXdt, 2);  h = p;  rv = find(reg_col > 0);
    lbH = lb;  ubH = ub;
    for v = 1:nv
        if reg_col(v) > 0, lbH{v} = [lb{v}, 0];  ubH{v} = [ub{v}, inf];
        else,              lbH{v} = [lb{v}, 0];  ubH{v} = [ub{v}, 0];   end
    end
    nm = 9;  R.Xi = repmat({zeros(p, nv)}, 1, nm);  R.ok = false(1, nm);  R.secs = zeros(1, nm);
    R.k0 = k0*ones(1, nm);  R.n = n*ones(1, nm);  R.off = zeros(nm, 2);
    keepv = @(v) h*(v == rv);
    for m = find(use)
        tic;
        switch m
            case {1, 2}                                   % RI-SINDy / LS-Hill ablation
                modes = {'drift', 'ls'};
                [Xi, ~, R.ok(m)] = fit_risindy(Theta, dXdt, lb, ub, reg_col, modes{m}, ri_opts, K_check);
            case 3                                        % bounded SINDy
                Xi = zeros(p, nv);
                for v = 1:nv, Xi(:,v) = stlsq_bounded(Theta, dXdt(:,v), lbH{v}, ubH{v}, lambda, nonzeros(keepv(v))); end
                R.ok(m) = true;
            case 4                                        % Hill removed from the library
                Xi = zeros(p, nv);
                for v = 1:nv, Xi(1:p-1,v) = stlsq_bounded(Theta(:,1:p-1), dXdt(:,v), lb{v}, ub{v}, lambda, []); end
                R.ok(m) = true;
            case 5                                        % Ensemble-SINDy
                N = size(Theta, 1);  nb = 100;  B = zeros(p, nv, nb);
                for b = 1:nb
                    idx = randi(N, N, 1);
                    for v = 1:nv, B(:,v,b) = stlsq_bounded(Theta(idx,:), dXdt(idx,v), lbH{v}, ubH{v}, lambda, nonzeros(keepv(v))); end
                end
                Xi = zeros(p, nv);
                for v = 1:nv
                    for j = 1:p
                        kept = squeeze(B(j,v,:));  kept = kept(kept ~= 0);
                        if numel(kept) >= 0.5*nb, Xi(j,v) = median(kept); end
                    end
                end
                R.ok(m) = true;
            case 6                                        % Nullcline-SINDy
                sc = @(off) nullcline_score(off, t, X, dXdt, libfun_kn, dvar, tau, k0, n, lbH, ubH, lambda, keepv);
                off = fminsearch(sc, [0 0], optimset('Display', 'off', 'MaxIter', 80));
                [~, Xi] = sc(off);  R.off(m,:) = off;  R.ok(m) = true;
            case {7, 8}                                   % SR3, (K0, n) searched / fixed
                [Xi, R.k0(m), R.n(m)] = sr3_fit(t, X, dXdt, libfun_kn, dvar, tau, lbH, ubH, rv, lambda, ...
                                                 sr3, m == 8, k0, n);
                R.ok(m) = true;
            case 9                                        % Traditional SINDy, no bounds
                Xi = zeros(p, nv);
                for v = 1:nv, Xi(:,v) = stlsq_bounded(Theta, dXdt(:,v), -inf(1,p), inf(1,p), lambda, []); end
                R.ok(m) = true;
        end
        Xi(abs(Xi) < lambda) = 0;
        R.Xi{m} = Xi;  R.secs(m) = toc;
    end
end

function [Xi, Xi_var, ok] = fit_risindy(Theta, dXdt, lb, ub, reg_col, mode, opts, K_check)
    % RI-SINDy through src/risindy.m. reg_col(v) is the regulatory column of
    % equation v (0 = none); those columns are never regressed. lb{v}, ub{v}
    % are PHYSICAL bounds on the other columns and are converted here to the
    % normalized units risindy.m works in. mode 'drift' = drift balance
    % (RI-SINDy); 'ls' = least squares on the residual (ablation).
    pinned = unique(reg_col(reg_col > 0));
    free   = setdiff(1:size(Theta, 2), pinned);
    cs = vecnorm(Theta(:, free), 2, 1);  ts = vecnorm(dXdt, 2, 1);
    lbN = cell(1, numel(lb));  ubN = lbN;
    for v = 1:numel(lb), lbN{v} = lb{v} .* cs / ts(v);  ubN{v} = ub{v} .* cs / ts(v); end
    f = @(XiN, XiN_var, vi, col_scale, target_scale) ...
        reg_coef(XiN, XiN_var, vi, col_scale, target_scale, Theta, dXdt, reg_col, pinned, free, mode);
    [Xi, Xi_var] = risindy(Theta, dXdt, f, pinned, lbN, ubN, opts);
    ok = true;
    if K_check > 0
        o = opts;  o.n_iter = K_check;
        Xi2 = risindy(Theta, dXdt, f, pinned, lbN, ubN, o);
        ok = all(abs(Xi2(pinned,:) - Xi(pinned,:)) <= 0.01*abs(Xi(pinned,:)) + 1e-6, 'all');
    end
end

function [pin_val, pin_var] = reg_coef(XiN, XiN_var, vi, cs, ts, Theta, dXdt, reg_col, pinned, free, mode)
    % Regulatory coefficient of equation vi, in normalized units.
    % 'drift': xi_R = -D_B/D_R (Eq. 25), variance by the delta method (Eq. 26-27).
    % 'ls':    xi_R = least-squares fit of the Hill column to the residual.
    % Both carry the sign bound xi_R >= 0 (the direction of regulation is known).
    pin_val = zeros(numel(pinned), 1);  pin_var = pin_val;
    if reg_col(vi) == 0, return; end
    h = reg_col(vi);  k = find(pinned == h);  cs = cs(:);  s = ts(vi);
    xiB  = XiN(free, vi) * s ./ cs(free);
    varB = XiN_var(free, vi) * s^2 ./ cs(free).^2;
    H = Theta(:, h);
    if strcmp(mode, 'drift')
        D_R = mean(H);
        xi_R = -mean(Theta(:, free) * xiB) / D_R;
        g = mean(Theta(:, free), 1)' / D_R;
    else
        r = dXdt(:, vi) - Theta(:, free) * xiB;
        xi_R = (H' * r) / (H' * H);
        g = (Theta(:, free)' * H) / (H' * H);
    end
    pin_val(k) = max(xi_R, 0) * cs(h) / s;
    pin_var(k) = sum(g.^2 .* varB) * cs(h)^2 / s^2;
end

function xi = stlsq_bounded(Theta, dxdt, lb, ub, lambda, keep)
    % sequentially thresholded least squares with lsqlin bounds; columns in
    % keep are never thresholded
    o = optimoptions('lsqlin', 'Display', 'none');
    active = true(size(Theta, 2), 1);
    for k = 1:15
        xi = zeros(size(Theta, 2), 1);
        xi(active) = lsqlin(Theta(:, active), dxdt, [], [], [], [], lb(active), ub(active), [], o);
        new_active = abs(xi) >= lambda & active;
        new_active(keep) = true;
        if isequal(new_active, active), break; end
        active = new_active;
    end
    xi(~active) = 0;
end

function [score, Xi] = nullcline_score(off, t, X, dXdt, libfun_kn, dvar, tau, k0, n, lbH, ubH, lambda, keepv)
    % bounded SINDy on data shifted by off; fit on the first 70% of the rows,
    % score on the last 30%
    Th = libfun_kn(X(:,1) + off(1), X(:,2) + off(2), get_delayed(t, X(:,dvar), tau) + off(dvar), k0, n);
    N = size(Th, 1);  tr = 1:round(0.7*N);  va = round(0.7*N)+1:N;
    Xi = zeros(size(Th, 2), size(dXdt, 2));
    for v = 1:size(dXdt, 2), Xi(:,v) = stlsq_bounded(Th(tr,:), dXdt(tr,v), lbH{v}, ubH{v}, lambda, nonzeros(keepv(v))); end
    res = dXdt(va,:) - Th(va,:)*Xi;
    R2  = 1 - sum(res.^2, 'all') / max(sum((dXdt(va,:) - mean(dXdt(va,:), 1)).^2, 'all'), 1e-8);
    score = (1 - R2) + 0.01*nnz(Xi);
end

function [W, k0, n] = sr3_fit(t, X, dXdt, libfun_kn, dvar, tau, lbH, ubH, rv, lambda, sr3, fixed, k0_fix, n_fix)
    % relax-and-split: bounded least squares pulled toward a sparse copy W,
    % hard threshold on W (Hill exempt in its equation), and, unless fixed,
    % a nonlinear least-squares update of the Hill parameters (K0, n)
    nu = 0.05;  ts = vecnorm(dXdt, 2, 1);  d = get_delayed(t, X(:,dvar), tau);
    if fixed, k0 = k0_fix;  n = n_fix; else, k0 = sr3.start(1);  n = sr3.start(2); end
    lo = optimoptions('lsqlin', 'Display', 'none');
    no = optimoptions('lsqnonlin', 'Display', 'off', 'MaxIterations', 60);
    p = numel(lbH{1});  W = zeros(p, numel(lbH));
    for outer = 1:15
        Th  = libfun_kn(X(:,1), X(:,2), d, k0, n);
        csS = vecnorm(Th, 2, 1);  csS = max(csS, 1e-3*median(csS));   % colscale floor
        ThN = Th ./ csS;  Xi = zeros(size(W));
        for v = 1:numel(lbH)
            xiN = lsqlin([ThN; eye(p)/sqrt(nu)], [dXdt(:,v)/ts(v); (W(:,v).*csS'/ts(v))/sqrt(nu)], ...
                         [], [], [], [], lbH{v}.*csS/ts(v), ubH{v}.*csS/ts(v), [], lo);
            Xi(:,v) = xiN * ts(v) ./ csS';
        end
        W = Xi;  W(abs(W) < lambda) = 0;  W(p,rv) = Xi(p,rv);
        if fixed, continue; end
        best = inf;  starts = [k0, n; sr3.p_lb + rand(3,2).*(sr3.p_ub - sr3.p_lb)];
        for s = 1:size(starts, 1)
            [q, cost] = lsqnonlin(@(q) sr3_residual(q, X, d, dXdt, Xi, libfun_kn), starts(s,:), sr3.p_lb, sr3.p_ub, no);
            if cost < best, best = cost;  k0 = q(1);  n = q(2); end
        end
    end
end

function res = sr3_residual(q, X, d, dXdt, Xi, libfun_kn)
    % model residual with Hill parameters q = [K0, n]; the last entry keeps
    % the Hill column from vanishing
    Th  = libfun_kn(X(:,1), X(:,2), d, q(1), q(2));
    res = [reshape(Th*Xi - dXdt, [], 1); 5/max(norm(Th(:,end)), 1e-6)];
end

function sh = hill_share(Theta, xi, h)
    % share of the equation's mean production carried by the Hill term
    contrib = xi' .* mean(Theta, 1);
    pos = contrib(contrib > 0);
    sh = 0;  if ~isempty(pos), sh = max(contrib(h), 0) / sum(pos); end
end

function X = simulate(Xi, libfun, t, Xdata, dvar, tau, dt, T, off)
    % delay-aware Euler step from the first data point; the measured delayed
    % variable is the history for t < tau; off is a state offset of the library
    N = round(T/dt) + 1;  L = round(tau/dt);
    X = nan(N, 2);  X(1,:) = Xdata(1,:);
    for k = 2:N
        if k-1-L >= 1, d = X(k-1-L, dvar); else, d = interp1(t, Xdata(:,dvar), max((k-2)*dt - tau, 0)); end
        X(k,:) = X(k-1,:) + dt * (libfun(X(k-1,1) + off(1), X(k-1,2) + off(2), d + off(dvar)) * Xi);
        if any(~isfinite(X(k,:))) || any(abs(X(k,:)) > 1e3), X(k:end,:) = NaN;  break; end
    end
end

function s = score_model(Xsim, Xd, dt, osc_frac)
    % behaviour of a free-running model against the data window
    W = Xsim(1:size(Xd,1), :);
    s.rmse    = sqrt(mean((W - Xd).^2, 1));
    s.rel     = vecnorm(W - Xd) ./ vecnorm(Xd);
    s.rel_sys = norm(W - Xd, 'fro') / norm(Xd, 'fro');       % system-wide, both variables
    s.level   = mean(W, 1) ./ mean(Xd, 1) - 1;
    s.amp     = std(W, 0, 1) ./ std(Xd, 0, 1);
    late      = Xsim(round(end/2):end, :);
    s.sustained = all(isfinite(late(:))) && all(std(late, 0, 1) > osc_frac * std(Xd, 0, 1));
    s.period = NaN;  s.lag = NaN;
    if isequal(Xsim, Xd), late = Xd; end                    % the data themselves: whole window
    if s.sustained || isequal(Xsim, Xd)
        u = late(:,1) - mean(late(:,1));  w = late(:,2) - mean(late(:,2));
        [ac, lg] = xcorr(u, min(round(20/dt), numel(u) - 1), 'coeff');     % period: first
        ac = ac(lg > 0);  lg = lg(lg > 0);  z = find(ac < 0, 1);           % autocorrelation peak
        if ~isempty(z), [~, i] = max(ac(z:end));  s.period = lg(z + i - 1) * dt; end
        [cc, lags] = xcorr(w, u, round(6/dt), 'coeff');
        cc(lags < 0) = -inf;  [~, ix] = max(cc);  s.lag = lags(ix) * dt;
    end
end

function [period, gain] = linear_mode(Xi, libfun, dvar, tau, scale)
    % Oscillatory mode of the model linearized at its fixed point:
    % det(s I - A - B exp(-s tau)) = 0, A = dF/dz, B = dF/dz(t - tau).
    % Returns the period 2 pi / imag(s) and the amplitude multiplier per
    % period exp(real(s) period) of the complex root with the largest real
    % part (NaN if there is none).
    period = NaN;  gain = NaN;
    rhs = @(z, d) libfun(z(1), z(2), d) * Xi;
    o = optimoptions('lsqnonlin', 'Display', 'off');
    best = inf;  zs = [NaN NaN];
    for a = [0.3 1 2]
        for b = [0.3 1 2]
            [z, r] = lsqnonlin(@(z) rhs(z, z(dvar))', [a b] .* scale, [0 0], 10*scale, o);
            if r < best, best = r;  zs = z; end
        end
    end
    if best > 1e-10 * max(1, max(scale))^2, return; end
    h = 1e-6 * max(1, max(scale));  A = zeros(2);  B = zeros(2);
    for j = 1:2
        e = zeros(1, 2);  e(j) = h;
        A(:,j) = (rhs(zs + e, zs(dvar)) - rhs(zs - e, zs(dvar)))' / (2*h);
    end
    B(:,dvar) = (rhs(zs, zs(dvar) + h) - rhs(zs, zs(dvar) - h))' / (2*h);
    ce = @(s) det((s(1) + 1i*s(2))*eye(2) - A - B*exp(-(s(1) + 1i*s(2))*tau));
    found = [];
    for re0 = [-2 -1 -0.3 0 0.3]
        for im0 = [0.5 1 1.5 2.5 4]
            [s, r] = lsqnonlin(@(s) [real(ce(s)); imag(ce(s))], [re0 im0], [], [], o);
            if r < 1e-12 && abs(s(2)) > 1e-3, found(end+1) = s(1) + 1i*abs(s(2)); end %#ok<AGROW>
        end
    end
    if isempty(found), return; end
    [~, k] = max(real(found));
    period = 2*pi / imag(found(k));
    gain   = exp(real(found(k)) * period);
end
