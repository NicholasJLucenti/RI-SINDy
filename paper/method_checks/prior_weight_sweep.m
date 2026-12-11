%% Sensitivity of RI-SINDy to its Spike-and-Slab settings, v0 and w_max (Fig S9)
% A term stays in the regression while its weight w = 1/(pi*v1 + (1 - pi)*v0) is below w_max.
% Part 1: synthetic Hes1 (n = 9, 5% noise, 10 realizations). Part 2: the six p53 cells.
% A fit that does not converge counts as a failure; errors are over converged fits.

clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));
root = fullfile(thisDir, '..', '..');
addpath(genpath(fullfile(root, 'src')));
addpath(fullfile(root, 'paper', 'shared'));

%% Settings
rng(42);                                % noise realizations, as hes1_sensitivity.m
v0_list   = 10.^(-6:-2);                % paper value 1e-4
wmax_list = 10.^(0.5:0.5:4);            % paper value 100
v1 = 1;                                 % paper value, not swept
lambda = 0.05;  K_check = 100;  T_sim = 120;  osc_frac = 0.2;
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, ...
                 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
nV = numel(v0_list);  nW = numel(wmax_list);
opt_at = @(i, j) setfield(setfield(ri_opts, 'w_threshold', wmax_list(j)), ...
                          'prior_params', struct('v0', v0_list(i), 'v1', v1));

%% Part 1: synthetic Hes1
n_rep = 10;  dt = 0.05;  dt_sample = 0.5;  T_obs = 12;  f_prior = 0.9;
a = 1.8;  d = 1.8;  K0 = 2.7;  tau = 0.30;  n_true = 9;  b = 10;  c = 2;
reg_col = [6, 0];  dvar = 2;
libfun_kn = @(m, p, dd, k0, n) [ones(size(m)), m, m.^2, p, p.^2, 1 ./ (1 + (max(dd, 0)/k0).^n)];
lb = {[0, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf]};
ub = {[0, -f_prior*a, 0, 0, 0], [0, inf, inf, -f_prior*d, 0]};
Xi_true = [0 0; -a c; 0 0; 0 -d; 0 0; b 0];
D5 = arrayfun(@(r) wrap_twin(a, b, c, d, K0, n_true, tau, T_obs, dt_sample, dt, 0.05), 1:n_rep, 'UniformOutput', false);

H = struct('ex', zeros(nV, nW), 'exm', zeros(nV, nW), 'ok', zeros(nV, nW), ...
           'rel', nan(nV, nW, n_rep), 'herr', nan(nV, nW, n_rep));
for i = 1:nV
    for j = 1:nW
        for r = 1:n_rep
            s = fit_score(D5{r}, K0, n_true, lambda, opt_at(i, j), K_check, lb, ub, libfun_kn, reg_col, ...
                          dvar, tau, dt, T_sim, osc_frac, Xi_true);
            H.ex(i,j)  = H.ex(i,j)  + s.ex_both(1) / n_rep;
            H.exm(i,j) = H.exm(i,j) + s.ex_m(1) / n_rep;
            H.ok(i,j)  = H.ok(i,j)  + s.ok / n_rep;
            if s.ok, H.rel(i,j,r) = s.rel(1);  H.herr(i,j,r) = abs(s.herr(1)); end
            if i == 1 && j == 1, Sref(r) = s; end %#ok<SAGROW>
        end
    end
    fprintf('Part 1: v0 = %g done\n', v0_list(i));
end
H.rel = mean(H.rel, 3, 'omitnan');  H.herr = mean(H.herr, 3, 'omitnan');
bnd_ex = mean(arrayfun(@(s) s.ex_both(2), Sref));  bnd_rel = mean(arrayfun(@(s) s.rel(2), Sref));

%% Part 2: p53 data
n_cells = 6;  dtp = 0.05;  sg_window = 7;  tau_p = 1.0;  k0_p = 0.4;  n_p = 4;  t_half = 0.5;
reg_p = [0, 7];  dvar_p = 1;  target = logical([0 0 0 1 0 0 1]);
lib_p = @(x, y, dd, k0, n) [ones(size(x)), x, x.^2, y, y.^2, x.*y, max(dd,0).^n ./ (k0^n + max(dd,0).^n)];
bounds_p = @(y, th) deal({[0, -inf, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf, -inf]}, ...
                         {[inf, 0, 0, 0, 0, -log(2)/(th*mean(y))], [0, inf, inf, -log(2)/th, 0, 0]});
Dp = cell(n_cells, 1);
for cc = 1:n_cells
    A = readmatrix(fullfile(root, 'p53 Data', sprintf('p53_cell%d.csv', cc)));
    t = (0:dtp:A(end,1))';
    x = max(interp1(A(:,1), sgolayfilt(A(:,2), 3, sg_window), t, 'spline'), 0);
    y = max(interp1(A(:,1), sgolayfilt(A(:,3), 3, sg_window), t, 'spline'), 0);
    Dp{cc} = struct('t', t, 'X', [x, y], 'dXdt', [smooth_derivative(x, dtp, 3, 11), smooth_derivative(y, dtp, 3, 11)]);
end
P = struct('ex', zeros(nV, nW), 'os', zeros(nV, nW), 'ok', zeros(nV, nW), 'sh', nan(nV, nW));
for i = 1:nV
    for j = 1:nW
        shc = nan(n_cells, 1);
        for cc = 1:n_cells
            rr = score_cell(Dp{cc}, k0_p, n_p, tau_p, t_half, lambda, opt_at(i, j), K_check, lib_p, bounds_p, ...
                            reg_p, dvar_p, target, dtp, T_sim, osc_frac);
            P.ok(i,j) = P.ok(i,j) + rr.ok;  P.ex(i,j) = P.ex(i,j) + rr.exact(1);  P.os(i,j) = P.os(i,j) + rr.sust(1);
            shc(cc) = rr.share(1);
            if i == 1 && j == 1, Rref(cc) = rr; end %#ok<SAGROW>
        end
        P.sh(i,j) = mean(shc, 'omitnan');
    end
    fprintf('Part 2: v0 = %g done\n', v0_list(i));
end

%% Results
show = @(name, Mx, fmt) fprintf('\n%s   (rows v0, columns w_max)\n%10s%s\n%s', name, '', ...
        sprintf('%9.3g', wmax_list), sprintf(['%10.0e' repmat(fmt, 1, nW) '\n'], [v0_list(:), Mx]'));
xi_star = nan(nV, nW);
for i = 1:nV
    for j = 1:nW
        pis = (1/wmax_list(j) - v0_list(i)) / (v1 - v0_list(i));
        if pis > 0 && pis < 1, xi_star(i,j) = sqrt(2*v0_list(i)*log((v1/v0_list(i)) / (1/pis - 1))); end
    end
end
fprintf('\nPaper setting: v0 = 1e-4, v1 = 1, w_max = 100, lambda = %.2f (physical units, applied at the end).\n', lambda);
show('Normalized |xi| below which a term is dropped at a weight fixed point (NaN: never dropped)', xi_star, '%9.3f');
fprintf('\n=== PART 1: synthetic Hes1, truth n = %d, 5%% noise, %d realizations ===\n', n_true, n_rep);
show('RI-SINDy: both equations exact (%)', 100*H.ex, '%9.0f');
show('RI-SINDy: mRNA equation exact (%)', 100*H.exm, '%9.0f');
show('RI-SINDy: converged (%)', 100*H.ok, '%9.0f');
show('RI-SINDy: system-wide rel L2 vs truth (converged fits)', H.rel, '%9.3f');
show('RI-SINDy: |Hill coefficient error| % (converged fits)', H.herr, '%9.1f');
fprintf('\nBounded SINDy (no v0, w_max), lambda = %.2f: both exact %.0f%%, rel L2 %.3f\n', lambda, 100*bnd_ex, bnd_rel);
fprintf('\n=== PART 2: p53 data, six cells, central setting ===\n');
show('RI-SINDy: cells with Mdm2 equation {y, Hill}', P.ex, '%9d');
show('RI-SINDy: cells oscillating', P.os, '%9d');
show('RI-SINDy: cells converged', P.ok, '%9d');
show('RI-SINDy: Hill share (mean over converged cells)', P.sh, '%9.2f');
fprintf('\nBounded SINDy (no v0, w_max): cells {y, Hill} %d, oscillating %d\n', ...
        sum(arrayfun(@(r) r.exact(2), Rref)), sum(arrayfun(@(r) r.sust(2), Rref)));

%% Figures
ledges = @(v) exp([log(v(1)) - (log(v(2))-log(v(1)))/2, (log(v(1:end-1)) + log(v(2:end)))/2, ...
                   log(v(end)) + (log(v(end))-log(v(end-1)))/2]);
pad = @(z) [z, z(:,end); z(end,:), z(end,end)];
[XX, YY] = meshgrid(ledges(wmax_list), ledges(v0_list));
panels = {100*H.ex, [0 100], 'both eqs exact (%)', 'synthetic Hes1';
          H.rel,    [0 1],   'relative L2 error',  'synthetic Hes1';
          P.ex,     [0 n_cells], 'cells with \{y, Hill\}', 'p53 data';
          P.os,     [0 n_cells], 'cells oscillating',      'p53 data'};
fig = figure('Color', 'w', 'Position', [80 80 1200 950]);
tl = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for k = 1:4
    ax = nexttile(tl);
    pcolor(ax, XX, YY, pad(panels{k,1}));  clim(ax, panels{k,2});  cb = colorbar(ax);  cb.Label.String = panels{k,3};
    hold(ax, 'on');  plot(ax, 100, 1e-4, 'w*', 'MarkerSize', 14, 'LineWidth', 1.5);
    set(ax, 'XScale', 'log', 'YScale', 'log', 'XTick', [10 100 1000 10000], 'YTick', v0_list, 'Layer', 'top');
    xlabel(ax, 'w_{max}');  ylabel(ax, '\sigma_0^2');  title(ax, panels{k,4}, 'FontWeight', 'normal');
end
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);

%% Local functions
function s = fit_score(Dr, k0, n, lam, opts, K_check, lb, ub, libfun_kn, reg_col, dvar, tau, dt, T_sim, osc_frac, Xi_true)
    Th = libfun_kn(Dr.X(:,1), Dr.X(:,2), get_delayed(Dr.t, Dr.X(:,2), tau), k0, n);
    [Xr, ~, ok] = fit_risindy(Th, Dr.dXdt, lb, ub, reg_col, 'drift', opts, K_check);
    Xr(abs(Xr) < lam) = 0;
    XS = zeros(6, 2);
    XS(:,1) = stlsq_bounded(Th, Dr.dXdt(:,1), [lb{1}, 0], [ub{1}, inf], lam, 6);
    XS(:,2) = stlsq_bounded(Th, Dr.dXdt(:,2), [lb{2}, 0], [ub{2}, 0],   lam, []);
    M = {Xr, XS};  okm = [ok, true];  st = Xi_true ~= 0;  s.ok = ok;
    s.ex_m = zeros(1, 2);  s.ex_both = zeros(1, 2);  s.herr = nan(1, 2);  s.rel = nan(1, 2);
    lib = @(u, v, w) libfun_kn(u, v, w, k0, n);
    for m = 1:2
        if ~okm(m), continue; end
        s.ex_m(m)    = isequal(M{m}(:,1) ~= 0, st(:,1));
        s.ex_both(m) = isequal(M{m} ~= 0, st);
        s.herr(m)    = 100*(M{m}(6,1) - Xi_true(6,1)) / Xi_true(6,1);
        if T_sim > 0
            sc = score_model(simulate(M{m}, lib, Dr.t, Dr.X, dvar, tau, dt, T_sim, [0 0]), Dr.Xc, dt, osc_frac);
            s.rel(m) = min(sc.rel_sys, 2);             % a diverged model scores 2
            if isnan(sc.rel_sys), s.rel(m) = 2; end
        end
    end
end

function Dr = wrap_twin(a, b, c, d, K0, n, tau, T, dt_sample, dt, noise)
    [Dr.t, Dr.X, Dr.dXdt, Dr.Xc] = make_twin(a, b, c, d, K0, n, tau, T, dt_sample, dt, noise);
end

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
