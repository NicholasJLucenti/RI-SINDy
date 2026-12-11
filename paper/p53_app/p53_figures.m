%% p53-Mdm2 data: nine methods, trajectories and noise realizations (Figs 5, S4, S5)
% dx/dt = terms of [1, x, x^2, y, y^2, x*y]
% dy/dt = terms of [1, x, x^2, y, y^2, x*y] + xi_R*H(x(t - tau)),   H(u) = u^n/(K0^n + u^n)
% x is p53 and y Mdm2 in six cells (Geva-Zatorsky et al. 2006). The main-text cell is the
% converged cell with the median RI-SINDy error. Results are cached in paper/cache/p53_figures.mat.
clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));
root = fullfile(thisDir, '..', '..');
addpath(genpath(fullfile(root, 'src')));  addpath(fullfile(root, 'paper', 'utils'));
addpath(fullfile(root, 'paper', 'shared'));
dataDir = fullfile(root, 'p53 Data');
recompute = false;
cache_file = fullfile(root, 'paper', 'cache', 'p53_figures.mat');   % results only (gitignored)

%% Settings
seed = 42;                                % rng(seed) before (A) and before (B)
n_cells = 6;  dt = 0.05;  sg_window = 7;
tau = 1.0;  hill_k0 = 0.4;  hill_n = 4;
t_half_mdm2 = 0.5;  t_half_p53 = 0.5;  lambda = 0.05;
T_sim = 120;  osc_frac = 0.2;  T_show = 48;
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, ...
                 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
K_check = 100;
sr3 = struct('start', [0.5 2], 'p_lb', [0.05 1], 'p_ub', [1 10]);
noise_list = [0 0.02 0.05 0.10];  n_rep = 20;  n_mc = 100;

col_names = {'1','x','x^2','y','y^2','xy','H'};
reg_col = [0, 7];  dvar = 1;
libfun_kn = @(x, y, d, k0, n) [ones(size(x)), x, x.^2, y, y.^2, x.*y, max(d,0).^n ./ (k0^n + max(d,0).^n)];
target = {logical([0 0 0 1 0 0 1]), logical([1 0 0 0 0 1 0])};   % Mdm2 eq, p53 eq
labels = {'RI-SINDy', 'LS-Hill ablation', 'Bounded SINDy', 'Hill removed', 'Ensemble-SINDy', ...
          'Nullcline-SINDy', 'SR3, searched', 'SR3, fixed', 'Traditional SINDy'};
n_m = numel(labels);
bnd = @(y) deal({[0, -inf, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf, -inf]}, ...
                {[inf, 0, 0, 0, 0, -log(2)/(t_half_p53*mean(y))], [0, inf, inf, -log(2)/t_half_mdm2, 0, 0]});
settings = struct('seed', seed, 'dt', dt, 'sg', sg_window, 'tau', tau, 'k0', hill_k0, 'n', hill_n, ...
                  'th', [t_half_p53 t_half_mdm2], 'lambda', lambda, 'T_sim', T_sim, 'T_show', T_show, 'ri_opts', ri_opts, ...
                  'K_check', K_check, 'sr3', sr3, 'noise', noise_list, 'n_rep', n_rep, 'n_mc', n_mc, 'lib', func2str(libfun_kn));

%% Data
D = cell(1, n_cells);
for c = 1:n_cells
    A = readmatrix(fullfile(dataDir, sprintf('p53_cell%d.csv', c)));  t = (0:dt:A(end,1))';
    X = max([interp1(A(:,1), sgolayfilt(A(:,2), 3, sg_window), t, 'spline'), ...
             interp1(A(:,1), sgolayfilt(A(:,3), 3, sg_window), t, 'spline')], 0);
    D{c} = struct('A', A, 't', t, 'X', X, 'dX', [smooth_derivative(X(:,1), dt, 3, 11), smooth_derivative(X(:,2), dt, 3, 11)]);
end

%% Compute (or load the cache)
hit = false;
if ~recompute && isfile(cache_file), C = load(cache_file);  hit = isequal(C.settings, settings); end
if hit
    res = C.res;  fprintf('Loaded cached results (%s)\n', cache_file);
else
    % (A) central fits
    rng(seed);
    res.A = struct('R', {cell(1, n_cells)}, 'sims', {cell(n_cells, n_m)}, 'band', {cell(1, n_cells)}, 'rel', nan(1, n_cells));
    for c = 1:n_cells
        t = D{c}.t;  X = D{c}.X;  [lb, ub] = bnd(X(:,2));
        R = fit_all_methods(t, X, D{c}.dX, libfun_kn, dvar, tau, hill_k0, hill_n, lb, ub, reg_col, lambda, ri_opts, K_check, sr3, true(1, n_m));
        res.A.R{c} = R;
        for m = 1:n_m
            lib = @(a, b, d) libfun_kn(a, b, d, R.k0(m), R.n(m));
            res.A.sims{c,m} = simulate(R.Xi{m}, lib, t, X, dvar, tau, dt, T_sim, R.off(m,:));
        end
        if R.ok(1)
            s = score_model(res.A.sims{c,1}, X, dt, osc_frac);  res.A.rel(c) = s.rel_sys;
        end
        fprintf('central fit, cell %d done\n', c);
    end
    lib0 = @(a, b, d) libfun_kn(a, b, d, hill_k0, hill_n);  nS = round(T_show/dt) + 1;
    for c = 1:n_cells                                % Monte Carlo band, seed 42 + cell
        if ~res.A.R{c}.ok(1), continue; end
        t = D{c}.t;  X = D{c}.X;  [lb, ub] = bnd(X(:,2));
        [~, Vr] = fit_risindy(lib0(X(:,1), X(:,2), get_delayed(t, X(:,1), tau)), D{c}.dX, lb, ub, reg_col, 'drift', ri_opts, 0);
        Xi = res.A.R{c}.Xi{1};
        [lo, hi] = mc_uq_propagate(@(Xs) first_rows(simulate(Xs, lib0, t, X, dvar, tau, dt, T_show, [0 0]), nS), ...
                                   Xi, Vr .* (Xi ~= 0), n_mc, 42 + c);
        res.A.band{c} = struct('lo', lo, 'hi', hi);
    end

    % (B) noise realizations
    rng(seed);
    res.B = noise_init(numel(noise_list), n_cells*n_rep, n_m);
    for l = 1:numel(noise_list)
        for c = 1:n_cells
            A = D{c}.A;  t = D{c}.t;
            for r = 1:n_rep
                if noise_list(l) == 0 && r > 1, break; end
                xa = A(:,2) + noise_list(l)*std(A(:,2))*randn(size(A,1), 1);
                ya = A(:,3) + noise_list(l)*std(A(:,3))*randn(size(A,1), 1);
                X = max([interp1(A(:,1), sgolayfilt(xa, 3, sg_window), t, 'spline'), ...
                         interp1(A(:,1), sgolayfilt(ya, 3, sg_window), t, 'spline')], 0);
                dXdt = [smooth_derivative(X(:,1), dt, 3, 11), smooth_derivative(X(:,2), dt, 3, 11)];
                [lb, ub] = bnd(X(:,2));
                R = fit_all_methods(t, X, dXdt, libfun_kn, dvar, tau, hill_k0, hill_n, lb, ub, reg_col, lambda, ri_opts, K_check, sr3, true(1, n_m));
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
conv = find(isfinite(res.A.rel));  [~, o] = sort(res.A.rel(conv));  c_main = conv(o(ceil(numel(conv)/2)));
fprintf('RI-SINDy system-wide rel L2 per cell (central): %s; main-text cell (median of converged): %d\n', ...
        mat2str(res.A.rel, 3), c_main);
print_noise_tables(res.B, labels, noise_list, {'Mdm2 = {y, H}', 'p53 = {1, xy}'}, {'p53', 'Mdm2'}, col_names);

%% Figures
opt = struct('dt', dt, 'T_show', T_show, 'species', {{'p53', 'Mdm2'}}, 'ylim', [0 1.2], 't_fit', [], ...
             'obs', [], 'band', [], 'ylab', 'normalized level');
for c = [c_main, setdiff(1:n_cells, c_main)]
    o = opt;  o.band = res.A.band{c};
    f = plot_method_grid(D{c}.t, D{c}.X, res.A.sims(c,:), res.A.R{c}.ok, labels, o);  f.Name = sprintf('p53_grid_cell%d', c);
    if c == c_main
        f = plot_noise_metrics(noise_list, noise_panels(res.B, {'Mdm2 eq = \{y, H\} (%)', 'p53 eq = \{1, xy\} (%)'}, ...
                           {'p53', 'Mdm2'}, [0 1.2], [0 0.6]), labels);  f.Name = 'p53_noise';
    end
end
fprintf('figure order: cell %d grid, noise, then cells %s\n', c_main, mat2str(setdiff(1:n_cells, c_main)));
