%% NF-kB data: sensitivity to the assumed delay tau and Hill exponent n (Fig S7)
% dx/dt = terms of [1, x, x^2, y, y^2, x*y]
% dy/dt = terms of [1, x, x^2, y, y^2, x*y] + xi_R*H(x(t - tau)),   H(u) = u^n/(K0^n + u^n)
% RI-SINDy and bounded SINDy, each cell over K0 and both half-life priors (36 fits per grid cell).
clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(thisDir, '..', '..', 'src')));
addpath(fullfile(thisDir, '..', '..', 'paper', 'shared'));
dt = 0.02;  lambda = 0.05;  T_sim = 40;  osc_frac = 0.2;  dvar = 1;  reg_col = [0, 7];
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
K_check = 100;  sr3 = struct('start', [0.4 2], 'p_lb', [0.05 1], 'p_ub', [1.5 20]);
libfun_kn = @(x, y, d, k0, n) [ones(size(x)), x, x.^2, y, y.^2, x.*y, max(d,0).^n ./ (k0^n + max(d,0).^n)];
names = {'tnf', 'il1b'};
for c = 1:2, D{c} = nfkb_load(fullfile(thisDir, '..', '..', 'NF-kB Data', ['nfkb_' names{c} '_raw.csv']), dt, true); end %#ok<SAGROW>
taus = [0.5 0.75 1.0 1.25];  ns = [2 4 6];  k0s = [0.3 0.5];  thy = [1/6 0.25 0.5];  thx = [0.25 0.5 1];
clean = [0 0 0 1 0 0 1]';
Zsh = nan(numel(ns), numel(taus), 2);  Zsu = Zsh;
fprintf('%5s %3s | %-44s | %-44s\n', 'tau', 'n', 'RI-SINDy: sust  clean  Hsh>=.9  med x/cyc  per(h)', 'Bounded SINDy: sust  clean  Hsh>=.9  med x/cyc  per(h)');
for ia = 1:numel(taus)
  a = taus(ia);
  for in = 1:numel(ns)
    n = ns(in);
    M = zeros(2, 4);  G = cell(2,1);  P = cell(2,1);  H = cell(2,1);  tot = 0;
    for c = 1:2
      t = D{c}.t;  X = D{c}.X;  dXdt = D{c}.dX;  x = X(:,1);  y = X(:,2);
      for k0 = k0s, for hy = thy, for hx = thx
        [lb, ub] = nfkb_bounds(y, hx, hy);
        R = fit_all_methods(t, X, dXdt, libfun_kn, dvar, a, k0, n, lb, ub, reg_col, lambda, ri_opts, K_check, sr3, logical([1 0 1 0 0 0 0 0 0]));
        lf = @(p, q, d) libfun_kn(p, q, d, k0, n);  Th = lf(x, y, get_delayed(t, x, a));  tot = tot + 1;
        for j = 1:2
          m = [1 3];  Xi = R.Xi{m(j)};
          sim = simulate(Xi, lf, t, X, dvar, a, dt, T_sim, [0 0]);  s = score_model(sim, X, dt, osc_frac);
          [~, g] = linear_mode(Xi, lf, dvar, a, mean(X));
          M(j,:) = M(j,:) + [s.sustained, isequal(Xi(:,2) ~= 0, clean ~= 0), hill_share(Th, Xi(:,2), 7) >= 0.9, R.ok(m(j))];
          G{j}(end+1) = g;  if s.sustained, P{j}(end+1) = s.period; end
          H{j}(end+1) = hill_share(Th, Xi(:,2), 7);
        end
      end, end, end
    end
    f = @(j) sprintf('%2d/%2d  %2d/%2d  %2d/%2d    %5.2f     %4.2f', M(j,1), tot, M(j,2), tot, M(j,3), tot, median(G{j}, 'omitnan'), median([P{j} NaN], 'omitnan'));
    fprintf('%5.2f %3d | %-44s | %-44s\n', a, n, f(1), f(2));
    for j = 1:2, Zsh(in, ia, j) = mean(H{j}, 'omitnan');  Zsu(in, ia, j) = 100*M(j,1)/tot; end
  end
end
fprintf('(data period 1.74 / 1.70 h; x/cyc = amplitude multiplier per cycle of the linearized model, >1 self-sustained)\n');

%% Figure
edges = @(v) [v(1) - (v(2)-v(1))/2, (v(1:end-1) + v(2:end))/2, v(end) + (v(end)-v(end-1))/2];
pad   = @(z) [z, z(:,end); z(end,:), z(end,end)];
[XX, YY] = meshgrid(edges(taus), edges(ns));
labels = {'RI-SINDy', 'Bounded SINDy'};  Z = {Zsh, Zsu};  cl = {'Hill share', 'fits oscillating (%)'};  lim = {[0 1], [0 100]};
fig = figure('Color', 'w', 'Position', [80 80 1200 950]);
tlo = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for m = 1:2
    for q = 1:2
        ax = nexttile(tlo);
        pcolor(ax, XX, YY, pad(Z{q}(:,:,m)));  clim(ax, lim{q});  cb = colorbar(ax);  cb.Label.String = cl{q};
        set(ax, 'XTick', taus, 'YTick', ns, 'Layer', 'top');
        xlabel(ax, 'delay \tau (h)');  ylabel(ax, 'Hill exponent n');  title(ax, labels{m}, 'FontWeight', 'normal');
    end
end
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);
