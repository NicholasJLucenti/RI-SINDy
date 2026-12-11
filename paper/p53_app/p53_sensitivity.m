%% p53-Mdm2 data: sensitivity to every assumed setting (Fig S3, Table S1)
% dx/dt = terms of [1, x, x^2, y, y^2, x*y]
% dy/dt = terms of [1, x, x^2, y, y^2, x*y] + xi_R*H(x(t - tau)),   H(u) = u^n/(K0^n + u^n)
% Sweeps over the six cells: (A) K0 x n, (B) half-life x tau, (C) lambda x eta, (D) sparsity prior.
% A RI-SINDy fit that does not converge counts as a failure. No random numbers.

clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(thisDir, '..', '..', 'src')));
addpath(fullfile(thisDir, '..', '..', 'paper', 'shared'));
dataDir = fullfile(thisDir, '..', '..', 'p53 Data');

%% Settings
n_cells = 6;  dt = 0.05;  sg_window = 7;
tau = 1.0;  hill_k0 = 0.4;  hill_n = 4;  t_half = 0.5;  lambda = 0.05;
T_sim = 120;  osc_frac = 0.2;
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, ...
                 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
K_check = 100;

k0_list    = 0.2:0.1:0.7;
n_list     = 1:6;
thalf_list = [15 20 30 45 60 90];          % min
tau_list   = [0.5 0.75 1.0 1.25 1.5 2.0];  % h
lam_list   = [0.01 0.02 0.05 0.1 0.2 0.5];
eta_list   = [0.1 0.2 0.4 0.6 0.8 1.0];
prior_list = {'SpikeSlab', 'Laplace', 'Horseshoe'};

reg_col   = [0, 7];  dvar = 1;  target = logical([0 0 0 1 0 0 1]);
libfun_kn = @(x, y, d, k0, n) [ones(size(x)), x, x.^2, y, y.^2, x.*y, max(d,0).^n ./ (k0^n + max(d,0).^n)];

%% Data
D = cell(n_cells, 1);
for c = 1:n_cells
    A = readmatrix(fullfile(dataDir, sprintf('p53_cell%d.csv', c)));
    t = (0:dt:A(end,1))';
    x = max(interp1(A(:,1), sgolayfilt(A(:,2), 3, sg_window), t, 'spline'), 0);
    y = max(interp1(A(:,1), sgolayfilt(A(:,3), 3, sg_window), t, 'spline'), 0);
    D{c} = struct('t', t, 'X', [x, y], 'dXdt', [smooth_derivative(x, dt, 3, 11), smooth_derivative(y, dt, 3, 11)]);
end
% bounds on [1, x, x^2, y, y^2, x*y]
bounds = @(y, th) deal({[0, -inf, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf, -inf]}, ...
                       {[inf, 0, 0, 0, 0, -log(2)/(th*mean(y))], [0, inf, inf, -log(2)/th, 0, 0]});
run_cell = @(c, k0, n, tu, th, lam, opts) score_cell(D{c}, k0, n, tu, th, lam, opts, K_check, ...
               libfun_kn, bounds, reg_col, dvar, target, dt, T_sim, osc_frac);

%% (A) K0 x n and (B) half-life x tau
grids = {n_list, k0_list, 'A';  tau_list, thalf_list, 'B'};
Z = struct();
for g = 1:2
    rows = grids{g,1};  cols = grids{g,2};
    sh = nan(numel(rows), numel(cols), 2);  ex = zeros(size(sh));  os = zeros(size(sh));
    for i = 1:numel(rows)
        for j = 1:numel(cols)
            if g == 1, k0 = cols(j);  n = rows(i);  tu = tau;     th = t_half;
            else,      k0 = hill_k0;  n = hill_n; tu = rows(i);  th = cols(j)/60; end
            shc = nan(n_cells, 2);
            for c = 1:n_cells
                r = run_cell(c, k0, n, tu, th, lambda, ri_opts);
                shc(c,:) = r.share;  ex(i,j,:) = ex(i,j,:) + reshape(r.exact, 1, 1, 2);
                os(i,j,:) = os(i,j,:) + reshape(r.sust, 1, 1, 2);
            end
            sh(i,j,:) = mean(shc, 1, 'omitnan');
        end
    end
    Z.(grids{g,3}) = struct('share', sh, 'exact', ex, 'sust', os);
    fprintf('sweep %s done\n', grids{g,3});
end

%% (C) lambda x eta
exC = zeros(numel(eta_list), numel(lam_list));  osC = exC;
exS = zeros(1, numel(lam_list));  osS = exS;
for i = 1:numel(eta_list)
    o = ri_opts;  o.eta_pin = eta_list(i);
    for j = 1:numel(lam_list)
        for c = 1:n_cells
            r = run_cell(c, hill_k0, hill_n, tau, t_half, lam_list(j), o);
            exC(i,j) = exC(i,j) + r.exact(1);  osC(i,j) = osC(i,j) + r.sust(1);
            if i == 1, exS(j) = exS(j) + r.exact(2);  osS(j) = osS(j) + r.sust(2); end
        end
    end
end
fprintf('sweep C done\n');

%% (D) sparsity prior
P = struct('ok', [], 'exact', [], 'sust', [], 'hill', [], 'hill_sd', []);
for q = 1:numel(prior_list)
    o = rmfield(ri_opts, 'prior');  o.prior = prior_list{q};
    okq = 0;  exq = 0;  osq = 0;  hq = [];  sq = [];
    for c = 1:n_cells
        r = run_cell(c, hill_k0, hill_n, tau, t_half, lambda, o);
        okq = okq + r.ok;  exq = exq + r.exact(1);  osq = osq + r.sust(1);
        if r.ok, hq(end+1) = r.hill;  sq(end+1) = r.hill_sd; end %#ok<AGROW>
    end
    P(q) = struct('ok', okq, 'exact', exq, 'sust', osq, 'hill', hq, 'hill_sd', sq);
end

%% Results
labels = {'RI-SINDy', 'Bounded SINDy'};
show = @(name, M, rl, cl, fmt) fprintf('\n%s   (rows %s, columns %s)\n%s', name, rl{1}, cl{1}, ...
        [sprintf('%8s', ''), sprintf('%8.2f', cl{2}), newline, ...
         sprintf(['%8.2f' repmat(fmt, 1, numel(cl{2})) '\n'], [rl{2}(:), M]')]);
for m = 1:2
    show(sprintf('(A) %s: Hill share', labels{m}),        Z.A.share(:,:,m), {'n', n_list}, {'K0', k0_list}, '%8.2f');
    show(sprintf('(A) %s: cells oscillating', labels{m}), Z.A.sust(:,:,m),  {'n', n_list}, {'K0', k0_list}, '%8.0f');
    show(sprintf('(A) %s: cells {y, Hill}', labels{m}),   Z.A.exact(:,:,m), {'n', n_list}, {'K0', k0_list}, '%8.0f');
    show(sprintf('(B) %s: Hill share', labels{m}),        Z.B.share(:,:,m), {'tau (h)', tau_list}, {'half-life (min)', thalf_list}, '%8.2f');
    show(sprintf('(B) %s: cells oscillating', labels{m}), Z.B.sust(:,:,m),  {'tau (h)', tau_list}, {'half-life (min)', thalf_list}, '%8.0f');
    show(sprintf('(B) %s: cells {y, Hill}', labels{m}),   Z.B.exact(:,:,m), {'tau (h)', tau_list}, {'half-life (min)', thalf_list}, '%8.0f');
end
show('(C) RI-SINDy: cells {y, Hill}',   exC, {'eta', eta_list}, {'lambda', lam_list}, '%8.0f');
show('(C) RI-SINDy: cells oscillating', osC, {'eta', eta_list}, {'lambda', lam_list}, '%8.0f');
fprintf('\n(C) Bounded SINDy vs lambda %s: cells {y, Hill} %s, cells oscillating %s\n', ...
        mat2str(lam_list), mat2str(exS), mat2str(osS));
tot = @(M) sum(M(:));
fprintf('\nOver all %d (A) and (B) settings x %d cells: oscillating cell-settings RI %d vs SINDy %d; {y, Hill} RI %d vs SINDy %d\n', ...
        numel(Z.A.sust(:,:,1)) + numel(Z.B.sust(:,:,1)), n_cells, ...
        tot(Z.A.sust(:,:,1)) + tot(Z.B.sust(:,:,1)), tot(Z.A.sust(:,:,2)) + tot(Z.B.sust(:,:,2)), ...
        tot(Z.A.exact(:,:,1)) + tot(Z.B.exact(:,:,1)), tot(Z.A.exact(:,:,2)) + tot(Z.B.exact(:,:,2)));
fprintf('\n(D) RI-SINDy, sparsity prior (central setting)\n');
fprintf('%-10s %10s %10s %12s %20s %18s\n', 'prior', 'converged', '{y, Hill}', 'oscillating', 'Hill coef', 'Hill posterior SD');
for q = 1:numel(prior_list)
    fprintf('%-10s %8d/%d %8d/%d %10d/%d %12.2f +/- %.2f %18.3f\n', prior_list{q}, P(q).ok, n_cells, P(q).exact, n_cells, ...
            P(q).sust, n_cells, mean(P(q).hill), std(P(q).hill), mean(P(q).hill_sd));
end

%% Figures
edges = @(v) [v(1) - (v(2)-v(1))/2, (v(1:end-1) + v(2:end))/2, v(end) + (v(end)-v(end-1))/2];
pad   = @(z) [z, z(:,end); z(end,:), z(end,end)];
spec  = {'A', k0_list, n_list, 'Hill half-saturation K_0', 'Hill exponent n', 'Hill parameters K_0 and n';
         'B', thalf_list, tau_list, 'half-life prior (min)', 'delay \tau (h)', 'half-life prior and delay'};
xtk = {k0_list(1:2:end), thalf_list(thalf_list ~= 20)};
for g = 1:2                                       % rows: methods; columns: Hill share, cells oscillating
    [XX, YY] = meshgrid(edges(spec{g,2}), edges(spec{g,3}));
    fig = figure('Color', 'w', 'Position', [80 80 1200 950]);
    tlo = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    fl = {'share', 'sust'};  cl = {'Hill share', 'cells oscillating'};  lim = {[0 1], [0 n_cells]};
    for m = 1:2
        for q = 1:2
            ax = nexttile(tlo);
            pcolor(ax, XX, YY, pad(Z.(spec{g,1}).(fl{q})(:,:,m)));  clim(ax, lim{q});  cb = colorbar(ax);  cb.Label.String = cl{q};
            set(ax, 'XTick', xtk{g}, 'YTick', spec{g,3}, 'Layer', 'top');
            xlabel(ax, spec{g,4});  ylabel(ax, spec{g,5});  title(ax, labels{m}, 'FontWeight', 'normal');
        end
    end
    set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);
end
[XX, YY] = meshgrid(exp(edges(log(lam_list))), edges(eta_list));
fig = figure('Color', 'w', 'Position', [80 80 1200 950]);
tlo = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
C3 = {exC, 'cells with \{y, Hill\}'; osC, 'cells oscillating'};
for q = 1:2
    ax = nexttile(tlo);
    pcolor(ax, XX, YY, pad(C3{q,1}));  clim(ax, [0 n_cells]);  cb = colorbar(ax);  cb.Label.String = C3{q,2};
    set(ax, 'XScale', 'log', 'XTick', lam_list(1:2:end), 'YTick', eta_list(2:end), 'Layer', 'top');
    xlabel(ax, '\lambda');  ylabel(ax, '\eta');  title(ax, 'RI-SINDy', 'FontWeight', 'normal');
end
ax = nexttile(tlo, [1 2]);
semilogx(ax, lam_list, exS, '-s', lam_list, osS, '--o', 'LineWidth', 1.8, 'MarkerSize', 8);  ylim(ax, [0 n_cells]);
set(ax, 'XTick', lam_list);  xlim(ax, [0.8*lam_list(1), 1.25*lam_list(end)]);  xlabel(ax, '\lambda');  ylabel(ax, 'cells');
legend(ax, {'\{y, Hill\}', 'oscillating'}, 'Location', 'eastoutside', 'Box', 'off');
title(ax, 'Bounded SINDy (no \eta)', 'FontWeight', 'normal');  box(ax, 'on');
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);

%% Local functions
function r = score_cell(Dc, k0, n, tu, th, lam, opts, K_check, libfun_kn, bounds, reg_col, dvar, target, dt, T_sim, osc_frac)
    t = Dc.t;  X = Dc.X;  [lb, ub] = bounds(X(:,2), th);
    Theta = libfun_kn(X(:,1), X(:,2), get_delayed(t, X(:,dvar), tu), k0, n);
    [Xi, Xi_var, ok] = fit_risindy(Theta, Dc.dXdt, lb, ub, reg_col, 'drift', opts, K_check);
    Xi(abs(Xi) < lam) = 0;
    XiS = zeros(7, 2);
    XiS(:,1) = stlsq_bounded(Theta, Dc.dXdt(:,1), [lb{1}, 0], [ub{1}, 0],   lam, []);
    XiS(:,2) = stlsq_bounded(Theta, Dc.dXdt(:,2), [lb{2}, 0], [ub{2}, inf], lam, 7);
    lib = @(a, b, d) libfun_kn(a, b, d, k0, n);
    M = {Xi, XiS};  use = [ok, true];
    r.ok = ok;  r.share = nan(1, 2);  r.exact = false(1, 2);  r.sust = false(1, 2);
    r.hill = Xi(7,2);  r.hill_sd = sqrt(Xi_var(7,2));
    for m = 1:2
        if ~use(m), continue; end
        r.share(m) = hill_share(Theta, M{m}(:,2), 7);
        r.exact(m) = isequal(M{m}(:,2)' ~= 0, target);
        s = score_model(simulate(M{m}, lib, t, X, dvar, tu, dt, T_sim, [0 0]), X, dt, osc_frac);
        r.sust(m) = s.sustained;
    end
end
