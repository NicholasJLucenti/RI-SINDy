%% Least squares with the known model structure on the experimental data (Fig S11)
% Hes1: mRNA {M, H}, protein {M, P}.  p53: p53 {1, xy}, Mdm2 {y, H}.  NF-kB: p65 {1, xy}, IkBa {y, H}.
% Fitted with and without the bounds of the bounded methods, against RI-SINDy and bounded SINDy.
% Data and settings as the three *_figures.m scripts. No random numbers.
clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));
root = fullfile(thisDir, '..');
addpath(genpath(fullfile(root, 'src')));
addpath(fullfile(root, 'paper', 'shared'));

%% Settings
lambda = 0.05;  osc_frac = 0.2;  K_check = 100;
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, ...
                 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
sr3 = struct('start', [1 2], 'p_lb', [0.05 1], 'p_ub', [10 20]);   % unused (SR3 not fitted here)
use = logical([1 0 1 0 0 0 0 0 0]);                                % RI-SINDy and bounded SINDy only
names = {'RI-SINDy', 'Bounded SINDy', 'Known-structure LS, bounded', 'Known-structure LS'};

%% Data
DS = {};

% Hes1: first 90% of the window fitted
dataDir = fullfile(root, 'Hes1 Data');
dt = 0.05;  t_half_mRNA = 24.1/60;  t_half_prot = 22.3/60;
M = readmatrix(fullfile(dataDir, 'interpmRNAData.csv'));  P = readmatrix(fullfile(dataDir, 'interpHes1Data.csv'));
t = linspace(0, 15, numel(M))';  X = [M, P];
S = false(6, 2);  S([2 6], 1) = true;  S([2 4], 2) = true;
DS{end+1} = struct('name', 'Hes1', 't', t, 'X', X, 'dX', [smooth_derivative(M, dt, 3, 11), smooth_derivative(P, dt, 3, 11)], ...
    'N', round(0.9 * numel(t)), 'dt', dt, 'tau', 0.25, 'k0', 2.7, 'n', 9, 'dvar', 2, 'reg_col', [6 0], 'T_sim', 120, ...
    'lib', @(m, p, d, k0, n) [ones(size(m)), m, m.^2, p, p.^2, 1 ./ (1 + (max(d, 0)/k0).^n)], 'S', S, ...
    'lb', {{[0, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf]}}, ...
    'ub', {{[0, -log(2)/t_half_mRNA, 0, 0, 0], [0, inf, inf, -log(2)/t_half_prot, 0]}}, ...
    'obs', {{readmatrix(fullfile(dataDir, 'mRNAtime.csv')), readmatrix(fullfile(dataDir, 'mRNA.csv')); ...
             readmatrix(fullfile(dataDir, 'hes1time.csv')), readmatrix(fullfile(dataDir, 'hes1.csv'))}});

% p53, six cells
lib_xy = @(x, y, d, k0, n) [ones(size(x)), x, x.^2, y, y.^2, x.*y, max(d,0).^n ./ (k0^n + max(d,0).^n)];
S = false(7, 2);  S([1 6], 1) = true;  S([4 7], 2) = true;
dt = 0.05;  sg_window = 7;  t_half_p53 = 0.5;  t_half_mdm2 = 0.5;
for c = 1:6
    A = readmatrix(fullfile(root, 'p53 Data', sprintf('p53_cell%d.csv', c)));  t = (0:dt:A(end,1))';
    X = max([interp1(A(:,1), sgolayfilt(A(:,2), 3, sg_window), t, 'spline'), ...
             interp1(A(:,1), sgolayfilt(A(:,3), 3, sg_window), t, 'spline')], 0);
    DS{end+1} = struct('name', sprintf('p53 cell %d', c), 't', t, 'X', X, ...
        'dX', [smooth_derivative(X(:,1), dt, 3, 11), smooth_derivative(X(:,2), dt, 3, 11)], ...
        'N', numel(t), 'dt', dt, 'tau', 1.0, 'k0', 0.4, 'n', 4, 'dvar', 1, 'reg_col', [0 7], 'T_sim', 120, 'lib', lib_xy, 'S', S, ...
        'lb', {{[0, -inf, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf, -inf]}}, ...
        'ub', {{[inf, 0, 0, 0, 0, -log(2)/(t_half_p53*mean(X(:,2)))], [0, inf, inf, -log(2)/t_half_mdm2, 0, 0]}}, 'obs', {{}});
end

% NF-kB, TNFa and IL-1b cells
dt = 0.02;  t_half_x = 0.5;  t_half_y = 0.25;  cells = {'tnf', 'il1b'};
for c = 1:2
    [t, X, dX] = prep_nfkb(fullfile(root, 'NF-kB Data', ['nfkb_' cells{c} '_raw.csv']), dt);
    DS{end+1} = struct('name', ['NF-kB ' cells{c}], 't', t, 'X', X, 'dX', dX, ...
        'N', numel(t), 'dt', dt, 'tau', 0.5, 'k0', 0.4, 'n', 2, 'dvar', 1, 'reg_col', [0 7], 'T_sim', 40, 'lib', lib_xy, 'S', S, ...
        'lb', {{[0, -inf, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf, -inf]}}, ...
        'ub', {{[inf, 0, 0, 0, 0, -log(2)/(t_half_x*mean(X(:,2)))], [0, inf, inf, -log(2)/t_half_y, 0, 0]}}, 'obs', {{}});
end

%% Fit, simulate, score
sims = cell(numel(DS), 4);
for i = 1:numel(DS)
    d = DS{i};  t = d.t;  X = d.X;  N = d.N;
    lib0 = @(a, b, h) d.lib(a, b, h, d.k0, d.n);
    R = fit_all_methods(t(1:N), X(1:N,:), d.dX(1:N,:), d.lib, d.dvar, d.tau, d.k0, d.n, d.lb, d.ub, ...
                        d.reg_col, lambda, ri_opts, K_check, sr3, use);
    Th = lib0(X(1:N,1), X(1:N,2), get_delayed(t(1:N), X(1:N,d.dvar), d.tau));
    lbH = cell(1, 2);  ubH = cell(1, 2);
    for v = 1:2
        lbH{v} = [d.lb{v}, 0];  ubH{v} = [d.ub{v}, inf * (d.reg_col(v) > 0)];
    end
    [Xb, Xu] = known_structure_fit(Th, d.dX(1:N,:), d.S, lbH, ubH);
    Xi = {R.Xi{1}, R.Xi{3}, Xb, Xu};  ok = [R.ok(1), R.ok(3), true, true];
    fprintf('\n--- %s (RI-SINDy converged: %d) ---\n', d.name, R.ok(1));
    fprintf('known structure, bounded:   %s\n', coef_str(Xb, d.S));
    fprintf('known structure, unbounded: %s\n', coef_str(Xu, d.S));
    fprintf('%-28s %6s %8s %8s %8s %8s %8s %8s\n', 'method', 'sust', 'amp x', 'amp y', 'lvl x', 'lvl y', 'RMSE', 'relL2');
    for m = 1:4
        Xs = simulate(Xi{m}, lib0, t, X, d.dvar, d.tau, d.dt, d.T_sim, [0 0]);
        if ~ok(m), Xs(:) = NaN; end                             % not converged: not drawn
        sims{i,m} = Xs;  s = score_model(Xs, X, d.dt, osc_frac);
        fprintf('%-28s %6d %8.2f %8.2f %+7.0f%% %+7.0f%% %8.3f %8.3f\n', names{m}, s.sustained, s.amp(1), s.amp(2), ...
                100*s.level(1), 100*s.level(2), sqrt(mean(s.rmse.^2)), s.rel_sys);
    end
end

%% Figure
rows = [1, 7, 8];                                           % Hes1, p53 cell 6, NF-kB TNFa
T_show = [15 48 24];
sp = {{'Hes1 mRNA', 'Hes1 protein'}, {'p53 (cell 6)', 'Mdm2 (cell 6)'}, {'p65 (TNF\alpha)', 'I\kappaB\alpha (TNF\alpha)'}};
order = [2 4 3 1];
cols = {[0 0.35 0.75], [0.6 0.6 0.6], [0.8 0.3 0], [0.95 0.65 0.3]};  lsty = {'-', '-', '-', ':'};
fig = figure('Color', 'w', 'Position', [40 40 1500 1150]);
tl = tiledlayout(fig, 3, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for r = 1:3
    d = DS{rows(r)};  tfit = d.t(d.N);
    for v = 1:2
        ax = nexttile(tl);  hold(ax, 'on');  box(ax, 'on');
        hd = plot(ax, d.t, d.X(:,v), 'k-', 'LineWidth', 2.5);
        if ~isempty(d.obs), plot(ax, d.obs{v,1}, d.obs{v,2}, 'ko', 'MarkerSize', 5, 'MarkerFaceColor', 'w'); end
        h = gobjects(1, 4);
        for m = order
            Xs = sims{rows(r), m};  tt = (0:size(Xs,1)-1)' * d.dt;
            h(m) = plot(ax, tt, Xs(:,v), lsty{m}, 'Color', cols{m}, 'LineWidth', 2.2);
        end
        if tfit < T_show(r), xline(ax, tfit, ':', 'LineWidth', 1.5); end
        xlim(ax, [0 T_show(r)]);  if r > 1, ylim(ax, [-0.05 1.1]); end    % unbounded LS on NF-kB leaves the axes
        title(ax, sp{r}{v}, 'FontWeight', 'normal');
        if r == 3, xlabel(ax, 'time (h)'); end
    end
end
lg = legend([hd h(order)], [{'data'}, names(order)], 'Orientation', 'horizontal', 'NumColumns', 5, 'Box', 'off');
lg.Layout.Tile = 'south';
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);

%% Local functions
function [Xb, Xu] = known_structure_fit(Theta, dXdt, S, lbH, ubH)
    [p, nv] = size(S);  Xb = zeros(p, nv);  Xu = zeros(p, nv);
    opt = optimoptions('lsqlin', 'Display', 'off');
    for v = 1:nv
        s = S(:,v);
        Xu(s,v) = Theta(:,s) \ dXdt(:,v);
        Xb(s,v) = lsqlin(Theta(:,s), dXdt(:,v), [], [], [], [], lbH{v}(s), ubH{v}(s), [], opt);
    end
end

function str = coef_str(Xi, S)
    str = '';
    for v = 1:size(S, 2)
        str = [str, sprintf('eq %d: %s   ', v, mat2str(Xi(S(:,v), v)', 4))]; %#ok<AGROW>
    end
end

function [t, X, dX] = prep_nfkb(fn, dt)
    T = readtable(fn, 'TextType', 'string');
    r = T(T.species == "p65_NT", :);  g = T(T.species == "IkBa_pct", :);
    tm = (0:5:795)';
    x = interp1(r.time_min, r.value, tm, 'linear', 'extrap');  y = interp1(g.time_min, g.value, tm, 'linear', 'extrap') / 100;
    [~, ip] = max(x(tm < 100));  [~, it] = min(x(ip:ip+30));  i0 = ip + it - 1;
    tm = tm(i0:end) - tm(i0);  x = x(i0:end);  y = y(i0:end);
    x = sgolayfilt(x, 3, 7);  y = sgolayfilt(y, 3, 7);
    x = (x - min(x)) / (max(x) - min(x));  y = (y - min(y)) / (max(y) - min(y));
    th = tm / 60;  t = (0:dt:th(end))';
    X = max([interp1(th, x, t, 'spline'), interp1(th, y, t, 'spline')], 0);
    dX = [smooth_derivative(X(:,1), dt, 3, 11), smooth_derivative(X(:,2), dt, 3, 11)];
end
