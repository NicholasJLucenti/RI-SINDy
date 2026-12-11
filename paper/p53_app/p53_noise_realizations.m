%% p53-Mdm2 data: repeated noise realizations, every method
% dx/dt = terms of [1, x, x^2, y, y^2, x*y]
% dy/dt = terms of [1, x, x^2, y, y^2, x*y] + xi_R*H(x(t - tau)),   H(u) = u^n/(K0^n + u^n)
% Noise of 2, 5 and 10% of each trace's SD at the 0.25 h samples; a fit that does not
% converge counts as a failure in the rates and is left out of the averages.

clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(thisDir, '..', '..', 'src')));
addpath(fullfile(thisDir, '..', '..', 'paper', 'shared'));
dataDir = fullfile(thisDir, '..', '..', 'p53 Data');

%% Settings
rng(42);                              % noise, bootstraps and SR3 restarts
n_cells = 6;  dt = 0.05;  sg_window = 7;
tau = 1.0;  hill_k0 = 0.4;  hill_n = 4;
t_half_mdm2 = 0.5;  t_half_p53 = 0.5;  lambda = 0.05;
T_sim = 120;  osc_frac = 0.2;
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, ...
                 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
K_check = 100;
sr3 = struct('start', [0.5 2], 'p_lb', [0.05 1], 'p_ub', [1 10]);
noise_list = [0 0.02 0.05 0.10];      % x SD of each trace
n_rep      = 20;

reg_col   = [0, 7];  dvar = 1;  target = logical([0 0 0 1 0 0 1]);
libfun_kn = @(x, y, d, k0, n) [ones(size(x)), x, x.^2, y, y.^2, x.*y, max(d,0).^n ./ (k0^n + max(d,0).^n)];
labels = {'RI-SINDy', 'RI loop, LS Hill', 'Bounded SINDy', 'Hill removed', 'Ensemble-SINDy', ...
          'Nullcline-SINDy', 'SR3, K0 n search', 'SR3, K0 n fixed', 'Traditional SINDy'};
n_m = numel(labels);  nL = numel(noise_list);
F = struct('n', zeros(nL, n_m), 'exact', zeros(nL, n_m), 'sust', zeros(nL, n_m), ...
           'p53', zeros(nL, n_m), 'conv', zeros(nL, n_m));
target_p53 = logical([1 0 0 0 0 1 0]);
S = cell(n_m, 2);
V = struct('share', {cell(nL, n_m)}, 'amp', {cell(nL, n_m)}, 'rx', {cell(nL, n_m)}, ...
           'ry', {cell(nL, n_m)}, 'rel', {cell(nL, n_m)}, 'hill', {cell(nL, n_m)});

%% Run
for l = 1:nL
  for c = 1:n_cells
    A  = readmatrix(fullfile(dataDir, sprintf('p53_cell%d.csv', c)));
    t  = (0:dt:A(end,1))';
    X0 = max([interp1(A(:,1), sgolayfilt(A(:,2), 3, sg_window), t, 'spline'), ...
              interp1(A(:,1), sgolayfilt(A(:,3), 3, sg_window), t, 'spline')], 0);
    for r = 1:n_rep
        if noise_list(l) == 0 && r > 1, break; end      % no noise: one fit is enough
        xa = A(:,2) + noise_list(l)*std(A(:,2))*randn(size(A,1), 1);
        ya = A(:,3) + noise_list(l)*std(A(:,3))*randn(size(A,1), 1);
        X  = max([interp1(A(:,1), sgolayfilt(xa, 3, sg_window), t, 'spline'), ...
                  interp1(A(:,1), sgolayfilt(ya, 3, sg_window), t, 'spline')], 0);
        dXdt = [smooth_derivative(X(:,1), dt, 3, 11), smooth_derivative(X(:,2), dt, 3, 11)];

        % bounds on [1, x, x^2, y, y^2, x*y]
        lb = {[0, -inf, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf, -inf]};
        ub = {[inf, 0, 0, 0, 0, -log(2)/(t_half_p53*mean(X(:,2)))], [0, inf, inf, -log(2)/t_half_mdm2, 0, 0]};

        R = fit_all_methods(t, X, dXdt, libfun_kn, dvar, tau, hill_k0, hill_n, lb, ub, reg_col, ...
                            lambda, ri_opts, K_check, sr3, true(1, n_m));
        for m = 1:n_m
            F.n(l,m) = F.n(l,m) + 1;
            if ~R.ok(m), continue; end
            F.conv(l,m) = F.conv(l,m) + 1;
            Xi  = R.Xi{m};  lib = @(a, b, d) libfun_kn(a, b, d, R.k0(m), R.n(m));
            Th  = lib(X(:,1) + R.off(m,1), X(:,2) + R.off(m,2), get_delayed(t, X(:,1), tau) + R.off(m,1));
            s   = score_model(simulate(Xi, lib, t, X, dvar, tau, dt, T_sim, R.off(m,:)), X0, dt, osc_frac);
            F.exact(l,m) = F.exact(l,m) + isequal(Xi(:,2)' ~= 0, target);
            F.sust(l,m)  = F.sust(l,m) + s.sustained;
            F.p53(l,m)   = F.p53(l,m) + isequal(Xi(:,1)' ~= 0, target_p53);
            S{m,1}{end+1} = char('0' + (Xi(:,1)' ~= 0));  S{m,2}{end+1} = char('0' + (Xi(:,2)' ~= 0));
            V.share{l,m}(end+1) = hill_share(Th, Xi(:,2), 7);
            V.amp{l,m}(end+1) = s.amp(1);   V.rx{l,m}(end+1) = s.rmse(1);
            V.ry{l,m}(end+1)  = s.rmse(2);  V.rel{l,m}(end+1) = s.rel_sys;  V.hill{l,m}(end+1) = Xi(7,2);
        end
    end
  end
  fprintf('noise %.0f%% done\n', 100*noise_list(l));
end

%% Results
ms = @(v) sprintf('%.2f+/-%.2f', mean(v, 'omitnan'), std(v, 'omitnan'));
fprintf('\n%-18s %6s %8s %8s %13s %13s %13s %13s %13s %13s\n', 'method', 'noise', '{y,Hill}', 'oscil.', ...
        'Hill share', 'amp p53', 'RMSE p53', 'RMSE Mdm2', 'rel L2 (sys)', 'Hill coef');
for m = 1:n_m
    for l = 1:nL
        fprintf('%-18s %5.0f%% %7.0f%% %7.0f%% %13s %13s %13s %13s %13s %13s\n', labels{m}, 100*noise_list(l), ...
                100*F.exact(l,m)/F.n(l,m), 100*F.sust(l,m)/F.n(l,m), ms(V.share{l,m}), ms(V.amp{l,m}), ...
                ms(V.rx{l,m}), ms(V.ry{l,m}), ms(V.rel{l,m}), ms(V.hill{l,m}));
    end
end
fprintf('(rates over %d fits per noise level, %d at 0%%; rel L2 is system-wide: both variables stacked)\n', ...
        n_cells*n_rep, n_cells);

fprintf('\nEquation structure: %% of all fits (non-converged fits count as failures) / %% of converged fits\n');
fprintf('%-18s %6s %10s %17s %19s\n', 'method', 'noise', 'converged', 'p53 = {1, xy}', 'Mdm2 = {y, Hill}');
for m = 1:n_m
    for l = 1:nL
        fprintf('%-18s %5.0f%% %9.0f%% %8.0f%% / %5.1f%% %10.0f%% / %5.1f%%\n', labels{m}, 100*noise_list(l), ...
                100*F.conv(l,m)/F.n(l,m), 100*F.p53(l,m)/F.n(l,m), 100*F.p53(l,m)/F.conv(l,m), ...
                100*F.exact(l,m)/F.n(l,m), 100*F.exact(l,m)/F.conv(l,m));
    end
end
cn = {'1', 'x', 'x^2', 'y', 'y^2', 'xy', 'H'};
nm_of = @(p) strjoin(cn(p == '1'), ',');  eq_name = {'p53', 'Mdm2'};
fprintf('\nMost frequent structures per method (converged fits, all noise levels pooled)\n');
for m = 1:n_m
    for v = 1:2
        if isempty(S{m,v}), continue; end
        [u, ~, k] = unique(S{m,v});  cnt = accumarray(k(:), 1);  [cnt, o] = sort(cnt, 'descend');  u = u(o);
        txt = arrayfun(@(i) sprintf('{%s} %.0f%%', nm_of(u{i}), 100*cnt(i)/sum(cnt)), 1:min(3, numel(u)), 'UniformOutput', false);
        fprintf('%-18s %-5s %s\n', labels{m}, eq_name{v}, strjoin(txt, ';  '));
    end
end

%% Figure
fig = figure('Color', 'w', 'Position', [60 60 1200 820]);
tl = tiledlayout(fig, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
mk = {'-o', '--s', '-^', ':x', '-.d', '--v', ':>', '-<', '--p'};
pn = {100*F.p53   ./ F.n, 'p53 eq = \{1, xy\} (%)', [-3 103];
      100*F.exact ./ F.n, 'Mdm2 eq = \{y, Hill\} (%)', [-3 103];
      100*F.sust  ./ F.n, 'sustained oscillation (%)', [-3 103];
      cellfun(@(v) mean(v, 'omitnan'), V.amp), 'p53 amplitude ratio', [0 1.2];
      cellfun(@(v) mean(v, 'omitnan'), V.rx),  'RMSE p53', [0 0.6];
      cellfun(@(v) mean(v, 'omitnan'), V.ry),  'RMSE Mdm2', [0 0.6]};
for q = 1:6
    ax = nexttile(tl);  hold(ax, 'on');  box(ax, 'on');
    h = gobjects(1, n_m);  grey = [0 0 0.12 0.24 0.36 0.46 0.56 0.66 0.74];
    for m = n_m:-1:1
        if m == 1, col = [0 0.35 0.75];  lw = 2.6;  ms = 9;  fc = col;
        else,      col = grey(m)*[1 1 1];  lw = 1.3;  ms = 7;  fc = 'w';  end
        h(m) = plot(ax, 100*noise_list, pn{q,1}(:,m), mk{m}, 'Color', col, 'LineWidth', lw, 'MarkerSize', ms, 'MarkerFaceColor', fc);
    end
    ylabel(ax, pn{q,2});  ylim(ax, pn{q,3});  xticks(ax, 100*noise_list);
    if q > 3, xlabel(ax, 'noise (% of SD)'); else, ax.XTickLabel = []; end
end
lg = legend(h, labels, 'Orientation', 'horizontal', 'NumColumns', 3, 'Box', 'off');  lg.Layout.Tile = 'south';
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);
