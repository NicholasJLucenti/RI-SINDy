%% Hes1 data: nine methods, trajectories and noise realizations (Figs 6, S5)
% (A) every method fitted to the data, RI-SINDy with its 90% Monte Carlo band
% (B) 20 noise realizations at 2, 5 and 10%, scored against the noise-free interpolant
% Results are cached in paper/cache/hes1_figures.mat; set recompute = true to refit.
clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));
root = fullfile(thisDir, '..', '..');
addpath(genpath(fullfile(root, 'src')));  addpath(fullfile(root, 'paper', 'utils'));
addpath(fullfile(root, 'paper', 'shared'));
dataDir = fullfile(root, 'Hes1 Data');
recompute = false;                        % true: refit even if the cache matches
cache_file = fullfile(root, 'paper', 'cache', 'hes1_figures.mat');

%% Settings
seed = 42;
dt = 0.05;  tau = 0.25;  hill_k0 = 2.7;  hill_n = 9;
t_half_mRNA = 24.1/60;  t_half_prot = 22.3/60;
train_frac = 0.9;  lambda = 0.05;  T_sim = 120;  osc_frac = 0.2;
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, ...
                 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
K_check = 100;
sr3 = struct('start', [1.5 4], 'p_lb', [0.5 1], 'p_ub', [10 20]);
noise_list = [0 0.02 0.05 0.10];  n_rep = 20;  dt_sample = 0.5;  n_mc = 100;

col_names = {'1','M','M^2','P','P^2','H'};
reg_col = [6, 0];  dvar = 2;
libfun_kn = @(m, p, d, k0, n) [ones(size(m)), m, m.^2, p, p.^2, 1 ./ (1 + (max(d, 0)/k0).^n)];
target = {logical([0 1 0 0 0 1]), logical([0 1 0 1 0 0])};   % mRNA eq, protein eq
labels = {'RI-SINDy', 'LS-Hill ablation', 'Bounded SINDy', 'Hill removed', 'Ensemble-SINDy', ...
          'Nullcline-SINDy', 'SR3, searched', 'SR3, fixed', 'Traditional SINDy'};
n_m = numel(labels);

%% Data
M = readmatrix(fullfile(dataDir, 'interpmRNAData.csv'));
P = readmatrix(fullfile(dataDir, 'interpHes1Data.csv'));
obs = {readmatrix(fullfile(dataDir, 'mRNAtime.csv')), readmatrix(fullfile(dataDir, 'mRNA.csv')); ...
       readmatrix(fullfile(dataDir, 'hes1time.csv')), readmatrix(fullfile(dataDir, 'hes1.csv'))};
t = linspace(0, 15, numel(M))';  X = [M, P];  N = round(train_frac * numel(t));
lb = {[0, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf]};
ub = {[0, -log(2)/t_half_mRNA, 0, 0, 0], [0, inf, inf, -log(2)/t_half_prot, 0]};

settings = struct('seed', seed, 'dt', dt, 'tau', tau, 'k0', hill_k0, 'n', hill_n, 'th', [t_half_mRNA t_half_prot], ...
                  'train_frac', train_frac, 'lambda', lambda, 'T_sim', T_sim, 'ri_opts', ri_opts, 'K_check', K_check, ...
                  'sr3', sr3, 'noise', noise_list, 'n_rep', n_rep, 'dt_sample', dt_sample, 'n_mc', n_mc, 'lib', func2str(libfun_kn));

%% Compute (or load the cache)
hit = false;
if ~recompute && isfile(cache_file)
    C = load(cache_file);  hit = isequal(C.settings, settings);
end
if hit
    res = C.res;  fprintf('Loaded cached results (%s)\n', cache_file);
else
    % (A) central fit
    rng(seed);
    fit = @(Xd, dXd) fit_all_methods(t(1:N), Xd(1:N,:), dXd(1:N,:), libfun_kn, dvar, tau, hill_k0, hill_n, lb, ub, ...
                                     reg_col, lambda, ri_opts, K_check, sr3, true(1, n_m));
    dXdt = [smooth_derivative(M, dt, 3, 11), smooth_derivative(P, dt, 3, 11)];
    R = fit(X, dXdt);
    res.A.R = R;  res.A.sims = cell(1, n_m);
    for m = 1:n_m
        lib = @(a, b, d) libfun_kn(a, b, d, R.k0(m), R.n(m));
        res.A.sims{m} = simulate(R.Xi{m}, lib, t, X, dvar, tau, dt, T_sim, R.off(m,:));
    end
    lib0 = @(a, b, d) libfun_kn(a, b, d, hill_k0, hill_n);
    [~, Vr] = fit_risindy(lib0(M(1:N), P(1:N), get_delayed(t(1:N), P(1:N), tau)), dXdt(1:N,:), lb, ub, reg_col, 'drift', ri_opts, 0);
    nS = numel(t);
    [lo, hi] = mc_uq_propagate(@(Xs) first_rows(simulate(Xs, lib0, t, X, dvar, tau, dt, t(end), [0 0]), nS), ...
                               R.Xi{1}, Vr .* (R.Xi{1} ~= 0), n_mc);
    res.A.band = struct('lo', lo, 'hi', hi);

    % (B) noise realizations
    rng(seed);
    res.B = noise_init(numel(noise_list), n_rep, n_m);
    for l = 1:numel(noise_list)
        for r = 1:n_rep
            if noise_list(l) == 0 && r > 1, break; end
            Xn = X;
            if noise_list(l) > 0
                ts = (0:dt_sample:t(end))';  Xs = interp1(t, X, ts);
                Xn = max(interp1(ts, Xs + noise_list(l) * std(Xs) .* randn(size(Xs)), t, 'spline'), 0);
            end
            dXn = [smooth_derivative(Xn(:,1), dt, 3, 11), smooth_derivative(Xn(:,2), dt, 3, 11)];
            Rn = fit(Xn, dXn);
            res.B = noise_score(res.B, l, r, Rn, 1, target, libfun_kn, t, Xn, X, dvar, tau, dt, T_sim, osc_frac, @simulate, @score_model);
        end
        fprintf('noise %.0f%% done\n', 100*noise_list(l));
    end
    if ~isfolder(fileparts(cache_file)), mkdir(fileparts(cache_file)); end
    save(cache_file, 'settings', 'res');  fprintf('Saved results to %s\n', cache_file);
end

%% Results
print_noise_tables(res.B, labels, noise_list, {'mRNA = {M, H}', 'protein = {M, P}'}, {'mRNA', 'protein'}, col_names);

%% Figures
opt = struct('dt', dt, 'T_show', 15, 'species', {{'mRNA', 'protein'}}, 'ylim', [-0.5 10], 't_fit', t(N), ...
             'obs', {obs}, 'band', res.A.band, 'ylab', 'concentration');
f = plot_method_grid(t, X, res.A.sims, res.A.R.ok, labels, opt);  f.Name = 'hes1_grid';
f = plot_noise_metrics(noise_list, noise_panels(res.B, {'mRNA eq = \{M, H\} (%)', 'protein eq = \{M, P\} (%)'}, ...
                   {'mRNA', 'protein'}, [0 2], [0 4]), labels);  f.Name = 'hes1_noise';
