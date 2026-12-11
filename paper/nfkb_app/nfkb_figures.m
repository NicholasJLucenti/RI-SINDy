%% NF-kB data: nine methods, trajectories and noise realizations (Figs 7, S5)
% dx/dt = terms of [1, x, x^2, y, y^2, x*y]
% dy/dt = terms of [1, x, x^2, y, y^2, x*y] + xi_R*H(x(t - tau)),   H(u) = u^n/(K0^n + u^n)
% (A) every method on both cells, RI-SINDy with its 90% Monte Carlo band
% (B) 20 noise realizations at 2, 5 and 10% per cell, scored against the clean series
% Results are cached in paper/cache/nfkb_figures.mat; set recompute = true to refit.
clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));
root = fullfile(thisDir, '..', '..');
addpath(genpath(fullfile(root, 'src')));  addpath(fullfile(root, 'paper', 'utils'));
addpath(fullfile(root, 'paper', 'shared'));
recompute = false;
cache_file = fullfile(root, 'paper', 'cache', 'nfkb_figures.mat');   % results only (gitignored)

%% Settings
seed_A = 1;  seed_B = 42;                 % rng(seed_A) before (A), rng(seed_B) before (B)
dt = 0.02;  tau = 0.5;  hill_k0 = 0.4;  hill_n = 2;
t_half_y = 0.25;  t_half_x = 0.5;  lambda = 0.05;
T_sim = 40;  T_show = 24;  osc_frac = 0.2;  drop_spike = true;
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
K_check = 100;
sr3 = struct('start', [0.4 2], 'p_lb', [0.05 1], 'p_ub', [1.5 20]);
noise_list = [0 0.02 0.05 0.10];  n_rep = 20;  n_mc = 100;

names = {'tnf', 'il1b'};  ttl = {'TNF\alpha', 'IL-1\beta'};  nc = 2;
col_names = {'1','x','x^2','y','y^2','xy','H'};
reg_col = [0, 7];  dvar = 1;
libfun_kn = @(x, y, d, k0, n) [ones(size(x)), x, x.^2, y, y.^2, x.*y, max(d,0).^n ./ (k0^n + max(d,0).^n)];
target = {logical([0 0 0 1 0 0 1]), logical([1 0 0 0 0 1 0])};   % IkBa eq, p65 eq
labels = {'RI-SINDy', 'LS-Hill ablation', 'Bounded SINDy', 'Hill removed', 'Ensemble-SINDy', ...
          'Nullcline-SINDy', 'SR3, searched', 'SR3, fixed', 'Traditional SINDy'};
n_m = numel(labels);
settings = struct('seed', [seed_A seed_B], 'dt', dt, 'tau', tau, 'k0', hill_k0, 'n', hill_n, 'th', [t_half_x t_half_y], ...
                  'lambda', lambda, 'T_sim', T_sim, 'T_show', T_show, 'drop', drop_spike, 'ri_opts', ri_opts, 'K_check', K_check, ...
                  'sr3', sr3, 'noise', noise_list, 'n_rep', n_rep, 'n_mc', n_mc, 'lib', func2str(libfun_kn));

%% Data
D = cell(1, nc);
for c = 1:nc, D{c} = nfkb_load(fullfile(root, 'NF-kB Data', ['nfkb_' names{c} '_raw.csv']), dt, drop_spike, 0); end

%% Compute (or load the cache)
hit = false;
if ~recompute && isfile(cache_file), C = load(cache_file);  hit = isequal(C.settings, settings); end
if hit
    res = C.res;  fprintf('Loaded cached results (%s)\n', cache_file);
else
    % (A) central fits
    rng(seed_A);
    res.A = struct('R', {cell(1, nc)}, 'sims', {cell(nc, n_m)}, 'band', {cell(1, nc)}, 'rel', nan(1, nc));
    lib0 = @(a, b, d) libfun_kn(a, b, d, hill_k0, hill_n);  nS = round(T_show/dt) + 1;
    for c = 1:nc
        t = D{c}.t;  X = D{c}.X;  [lb, ub] = nfkb_bounds(X(:,2), t_half_x, t_half_y);
        R = fit_all_methods(t, X, D{c}.dX, libfun_kn, dvar, tau, hill_k0, hill_n, lb, ub, reg_col, lambda, ri_opts, K_check, sr3, true(1, n_m));
        res.A.R{c} = R;
        for m = 1:n_m
            lib = @(a, b, d) libfun_kn(a, b, d, R.k0(m), R.n(m));
            res.A.sims{c,m} = simulate(R.Xi{m}, lib, t, X, dvar, tau, dt, T_sim, R.off(m,:));
        end
        if R.ok(1), s = score_model(res.A.sims{c,1}, X, dt, osc_frac);  res.A.rel(c) = s.rel_sys; end
    end
    for c = 1:nc                                     % Monte Carlo band, seed 42 + cell
        if ~res.A.R{c}.ok(1), continue; end
        t = D{c}.t;  X = D{c}.X;  [lb, ub] = nfkb_bounds(X(:,2), t_half_x, t_half_y);
        [~, Vr] = fit_risindy(lib0(X(:,1), X(:,2), get_delayed(t, X(:,1), tau)), D{c}.dX, lb, ub, reg_col, 'drift', ri_opts, 0);
        Xi = res.A.R{c}.Xi{1};
        [lo, hi] = mc_uq_propagate(@(Xs) first_rows(simulate(Xs, lib0, t, X, dvar, tau, dt, T_show, [0 0]), nS), ...
                                   Xi, Vr .* (Xi ~= 0), n_mc, 42 + c);
        res.A.band{c} = struct('lo', lo, 'hi', hi);
    end

    % (B) noise realizations
    rng(seed_B);
    res.B = noise_init(numel(noise_list), nc*n_rep, n_m);
    for l = 1:numel(noise_list)
        for c = 1:nc
            for r = 1:n_rep
                if noise_list(l) == 0 && r > 1, break; end
                Dn = nfkb_load(fullfile(root, 'NF-kB Data', ['nfkb_' names{c} '_raw.csv']), dt, drop_spike, noise_list(l));
                t = Dn.t;  X = Dn.X;  [lb, ub] = nfkb_bounds(X(:,2), t_half_x, t_half_y);
                R = fit_all_methods(t, X, Dn.dX, libfun_kn, dvar, tau, hill_k0, hill_n, lb, ub, reg_col, lambda, ri_opts, K_check, sr3, true(1, n_m));
                res.B = noise_score(res.B, l, (c-1)*n_rep + r, R, 2, target, libfun_kn, t, X, D{c}.X, dvar, tau, dt, ...
                                    T_sim, osc_frac, @simulate, @score_model);
            end
        end
        fprintf('noise %.0f%% done\n', 100*noise_list(l));
    end
    if ~isfolder(fileparts(cache_file)), mkdir(fileparts(cache_file)); end
    save(cache_file, 'settings', 'res');  fprintf('Saved results to %s\n', cache_file);
end

%% Results
fprintf('RI-SINDy system-wide rel L2 (central): TNFa %.3f, IL-1b %.3f\n', res.A.rel);
print_noise_tables(res.B, labels, noise_list, {'IkBa = {y, H}', 'p65 = {1, xy}'}, {'p65', 'IkBa'}, col_names);

%% Figures
opt = struct('dt', dt, 'T_show', T_show, 'species', {{'p65', 'I\kappaB\alpha'}}, 'ylim', [0 1.2], 't_fit', [], ...
             'obs', [], 'band', [], 'ylab', 'normalized level');
o = opt;  o.band = res.A.band{1};
f = plot_method_grid(D{1}.t, D{1}.X, res.A.sims(1,:), res.A.R{1}.ok, labels, o);  f.Name = 'nfkb_grid_tnf';
f = plot_noise_metrics(noise_list, noise_panels(res.B, {'I\kappaB\alpha eq = \{y, H\} (%)', 'p65 eq = \{1, xy\} (%)'}, ...
                       {'p65', 'I\kappaB\alpha'}, [0 1.2], [0 0.6]), labels);  f.Name = 'nfkb_noise';
o = opt;  o.band = res.A.band{2};
f = plot_method_grid(D{2}.t, D{2}.X, res.A.sims(2,:), res.A.R{2}.ok, labels, o);  f.Name = 'nfkb_grid_il1b';
