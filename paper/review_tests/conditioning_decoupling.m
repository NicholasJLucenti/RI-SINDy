%% =========================================================================
%  Conditioning gain from regulatory decoupling (replaces the Goodwin-based
%  condition_quantification.m, Fig 2)
%
%  RI-SINDy regresses only the polynomial block Theta_B; bounded SINDy
%  regresses [Theta_B, H] with the regulatory Hill column H inside. For
%  libraries of every monomial of the two states up to degree d = 1, 2, 3:
%    kappa_B   condition number of Theta_B (unit-L2-norm columns)
%    kappa_BH  condition number of [Theta_B, H] (unit-L2-norm columns)
%    ratio     kappa_BH / kappa_B, the conditioning gained by decoupling
%    R^2(H)    share of the Hill column's variance explained by the block
%    VIF_H     1 / (1 - R^2(H)): factor by which collinearity inflates the
%              variance of a regressed Hill coefficient. RI-SINDy does not
%              regress it (the drift balance sets it), so this factor is
%              removed entirely.
%  Why the effect is large: on a limit cycle the trajectory is a closed
%  curve, so every function of the states, the delayed Hill term included,
%  is a function of phase alone and is close to a low-degree polynomial in
%  the states. Real traces are less periodic and the effect is smaller.
%
%  Systems: the synthetic Hes1 model of hes1_twin_benchmark.m (noise-free,
%  whole-period window after burn-in, a = d = 1.8, K0 = 2.7, tau = 0.3) for
%  the benchmark truths n = 6, 9;
%  real Hes1 (training window), six p53 cells and two NF-kB cells with the
%  regulatory terms of their scripts.
%  Output (console): table of every quantity; flagship numbers.
%  Figure: (c) kappa/kappa_B vs degree, every dataset. (a) kappa with and without H vs degree, Hes1 twin; (b) VIF_H vs
%  degree, twin and real data.
% =========================================================================
clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));  root = fullfile(thisDir, '..', '..');
addpath(genpath(fullfile(root, 'src')));
degs = 1:3;
twin_n = [6 9];                   % Hill exponents of the benchmark truths (n = 2, 5 have no limit cycle at tau = 0.3)

%% --- SYSTEMS -------------------------------------------------------------
S = struct('name', {}, 'X', {}, 'H', {}, 'kind', {});
for n = twin_n
    b = 10*(n == 9) + 20*(n ~= 9);  c = 2*(n == 9) + 4*(n ~= 9);
    [t, X] = hes1_twin(1.8, b, c, 1.8, 2.7, n, 0.3, 12);
    S(end+1) = struct('name', sprintf('Hes1 twin, n = %d', n), 'X', X, ...
                      'H', 1 ./ (1 + (max(get_delayed(t, X(:,2), 0.3), 0)/2.7).^n), 'kind', 'twin'); %#ok<SAGROW>
end
M = readmatrix(fullfile(root, 'Hes1 Data', 'interpmRNAData.csv'));  P = readmatrix(fullfile(root, 'Hes1 Data', 'interpHes1Data.csv'));
t = linspace(0, 15, numel(M))';  N = round(0.9*numel(t));
H = 1 ./ (1 + (max(get_delayed(t, P, 0.25), 0)/2.7).^9);
S(end+1) = struct('name', 'Hes1 (data)', 'X', [M(1:N) P(1:N)], 'H', H(1:N), 'kind', 'real');
for c = 1:6
    A = readmatrix(fullfile(root, 'p53 Data', sprintf('p53_cell%d.csv', c)));  t = (0:0.05:A(end,1))';
    x = max(interp1(A(:,1), sgolayfilt(A(:,2), 3, 7), t, 'spline'), 0);  y = max(interp1(A(:,1), sgolayfilt(A(:,3), 3, 7), t, 'spline'), 0);
    d = max(get_delayed(t, x, 1.0), 0);
    S(end+1) = struct('name', sprintf('p53 cell %d', c), 'X', [x y], 'H', d.^4 ./ (0.4^4 + d.^4), 'kind', 'p53'); %#ok<SAGROW>
end
nm = {'tnf', 'il1b'};
for c = 1:2
    [t, X] = nfkb_prep(fullfile(root, 'NF-kB Data', ['nfkb_' nm{c} '_raw.csv']));
    d = max(get_delayed(t, X(:,1), 0.5), 0);
    S(end+1) = struct('name', ['NF-kB ' nm{c}], 'X', X, 'H', d.^4 ./ (0.4^4 + d.^4), 'kind', 'nfkb'); %#ok<SAGROW>
end

%% --- CONDITIONING --------------------------------------------------------
nS = numel(S);  kB = zeros(nS, 3);  kBH = kB;  R2 = kB;
for i = 1:nS
    for d = degs
        B = monomials(S(i).X, d);  BH = [B, S(i).H];
        kB(i,d)  = cond(B ./ vecnorm(B));  kBH(i,d) = cond(BH ./ vecnorm(BH));
        r = S(i).H - B*(B\S(i).H);  R2(i,d) = 1 - sum(r.^2) / sum((S(i).H - mean(S(i).H)).^2);
    end
end
vif = 1 ./ (1 - R2);  ratio = kBH ./ kB;

fprintf('Library: every monomial of the two states up to degree d; unit-L2-norm columns.\n\n');
fprintf('%-18s %2s %10s %10s %7s %8s %9s\n', 'system', 'd', 'kappa_B', 'kappa_BH', 'ratio', 'R2(H)', 'VIF_H');
for i = 1:nS
    for d = degs
        fprintf('%-18s %2d %10.1f %10.1f %7.2f %8.3f %9.1f\n', S(i).name, d, kB(i,d), kBH(i,d), ratio(i,d), R2(i,d), vif(i,d));
    end
end
tw = strcmp({S.kind}, 'twin');  rl = ~tw;
[mx, im] = max(ratio(tw,:), [], 'all', 'linear');  [it, idd] = ind2sub(size(ratio(tw,:)), im);  twn = find(tw);
fprintf('\nFlagship numbers\n');
fprintf('  Synthetic Hes1: decoupling lowers the condition number up to %.1f-fold (%s, d = %d); the polynomial\n', mx, S(twn(it)).name, idd);
fprintf('    block explains %.1f-%.1f%% of the Hill column at d >= 2 (VIF %.0f-%.0f), i.e. a regressed Hill\n', ...
        100*min(R2(tw,2:3), [], 'all'), 100*max(R2(tw,2:3), [], 'all'), min(vif(tw,2:3), [], 'all'), max(vif(tw,2:3), [], 'all'));
fprintf('    coefficient has its variance inflated by that factor; RI-SINDy removes it from the regression.\n');
fprintf('  Real data (Hes1, p53, NF-kB): condition-number ratio %.2f-%.2f, R^2(H) %.2f-%.2f, VIF %.1f-%.1f.\n', ...
        min(ratio(rl,:), [], 'all'), max(ratio(rl,:), [], 'all'), min(R2(rl,:), [], 'all'), max(R2(rl,:), [], 'all'), ...
        min(vif(rl,:), [], 'all'), max(vif(rl,:), [], 'all'));

%% --- FIGURE --------------------------------------------------------------
fig = figure('Color', 'w', 'Position', [80 200 1650 500]);
tl = tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
cols = lines(numel(twin_n));  mkr = {'o', 's', '^'};

ax1 = nexttile(tl);  hold(ax1, 'on');  box(ax1, 'on');  h = gobjects(1, numel(twin_n));
for j = 1:numel(twin_n)
    i = twn(j);
    h(j) = plot(ax1, degs, kBH(i,:), '-', 'Marker', mkr{j}, 'Color', cols(j,:), 'LineWidth', 1.8, 'MarkerSize', 9, 'MarkerFaceColor', cols(j,:));
    plot(ax1, degs, kB(i,:), '--', 'Marker', mkr{j}, 'Color', cols(j,:), 'LineWidth', 1.8, 'MarkerSize', 9);
end
hs = plot(ax1, nan, nan, 'k-', nan, nan, 'k--', 'LineWidth', 1.8);
set(ax1, 'YScale', 'log', 'XTick', degs);  xlim(ax1, [0.8 3.2]);
xlabel(ax1, 'polynomial degree d');  ylabel(ax1, 'condition number \kappa');
legend(ax1, [h, hs'], [arrayfun(@(n) sprintf('n = %d', n), twin_n, 'UniformOutput', false), {'with H', 'H removed'}], ...
       'Location', 'northwest', 'Box', 'off');

ax2 = nexttile(tl);  hold(ax2, 'on');  box(ax2, 'on');
for j = 1:numel(twin_n)
    plot(ax2, degs, vif(twn(j),:), '-', 'Marker', mkr{j}, 'Color', cols(j,:), 'LineWidth', 1.8, 'MarkerSize', 9, 'MarkerFaceColor', cols(j,:));
end
grp = {'real', 'p53', 'nfkb'};  gc = [0 0 0; 0.45 0.45 0.45; 0.7 0.7 0.7];  gl = {'Hes1 data', 'p53 data', 'NF-kB data'};  hg = gobjects(1, 3);
for g = 1:3
    k = strcmp({S.kind}, grp{g});
    hg(g) = errorbar(ax2, degs + 0.06*(g - 2), median(vif(k,:), 1), median(vif(k,:), 1) - min(vif(k,:), [], 1), ...
                     max(vif(k,:), [], 1) - median(vif(k,:), 1), 'd-', 'Color', gc(g,:), 'LineWidth', 1.8, 'MarkerSize', 9, 'MarkerFaceColor', gc(g,:));
end
yline(ax2, 1, 'k:', 'LineWidth', 1.2);
set(ax2, 'YScale', 'log', 'XTick', degs);  xlim(ax2, [0.8 3.2]);
xlabel(ax2, 'polynomial degree d');  ylabel(ax2, 'Hill variance inflation');
legend(ax2, hg, gl, 'Location', 'northwest', 'Box', 'off');

ax3 = nexttile(tl);  hold(ax3, 'on');  box(ax3, 'on');     % (c) ratio kappa / kappa_B, every dataset
for j = 1:numel(twin_n)
    plot(ax3, degs, ratio(twn(j),:), '-', 'Marker', mkr{j}, 'Color', cols(j,:), 'LineWidth', 1.8, 'MarkerSize', 9, 'MarkerFaceColor', cols(j,:));
end
for g = 1:3
    k = strcmp({S.kind}, grp{g});
    errorbar(ax3, degs + 0.06*(g - 2), median(ratio(k,:), 1), median(ratio(k,:), 1) - min(ratio(k,:), [], 1), ...
             max(ratio(k,:), [], 1) - median(ratio(k,:), 1), 'd-', 'Color', gc(g,:), 'LineWidth', 1.8, 'MarkerSize', 9, 'MarkerFaceColor', gc(g,:));
end
yline(ax3, 1, 'k:', 'LineWidth', 1.2);
set(ax3, 'XTick', degs);  xlim(ax3, [0.8 3.2]);
xlabel(ax3, 'polynomial degree d');  ylabel(ax3, '\kappa / \kappa_B');
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);

%% =========================================================================
function B = monomials(X, d)
    % every monomial of the two states up to degree d, constant first
    x = X(:,1);  y = X(:,2);  B = ones(size(x));
    for k = 1:d, for j = 0:k, B = [B, x.^(k-j) .* y.^j]; end, end %#ok<AGROW>
end

function [tg, X] = hes1_twin(a, b, c, d, K0, n, tau, T)
    % noise-free synthetic Hes1, same generator as hes1_twin_benchmark.m: 40 h burn-in discarded,
    % window = the whole number of limit-cycle periods that fits in T h
    T_burn = 40;  h = 0.0025;  Tf = T_burn + T + 10;  N = round(Tf/h) + 1;  t = (0:N-1)'*h - T_burn;  L = round(tau/h);
    M = zeros(N,1);  P = M;  M(1) = 0.7;  P(1) = 1.0;
    for k = 2:N
        if k-1-L >= 1, Pd = P(k-1-L); else, Pd = P(1); end
        M(k) = M(k-1) + h*(-a*M(k-1) + b/(1 + (Pd/K0)^n));  P(k) = P(k-1) + h*(c*M(k-1) - d*P(k-1));
    end
    w = t >= 0;  u = M(w) - mean(M(w));  tw = t(w);  up = tw(find(u(1:end-1) < 0 & u(2:end) >= 0));
    T = round(floor(T/mean(diff(up)))*mean(diff(up))/0.05)*0.05;
    tg = (0:0.05:T)';  X = [interp1(t, M, tg), interp1(t, P, tg)];
end

function [t, X] = nfkb_prep(fn)
    % as nfkb_data_comparisons.m: 5-min grid, first spike dropped, smoothed, min-max normalized
    T = readtable(fn, 'TextType', 'string');
    r = T(T.species == "p65_NT", :);  g = T(T.species == "IkBa_pct", :);  tm = (0:5:795)';
    x = interp1(r.time_min, r.value, tm, 'linear', 'extrap');  y = interp1(g.time_min, g.value, tm, 'linear', 'extrap') / 100;
    [~, ip] = max(x(tm < 100));  [~, i1] = min(x(ip:ip+30));  i0 = ip + i1 - 1;
    tm = tm(i0:end) - tm(i0);  x = sgolayfilt(x(i0:end), 3, 7);  y = sgolayfilt(y(i0:end), 3, 7);
    x = (x - min(x)) / (max(x) - min(x));  y = (y - min(y)) / (max(y) - min(y));
    th = tm / 60;  t = (0:0.02:th(end))';  X = max([interp1(th, x, t, 'spline'), interp1(th, y, t, 'spline')], 0);
end
