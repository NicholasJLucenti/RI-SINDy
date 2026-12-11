%% Runtime of every method relative to one bounded SINDy fit (Table S2)
% Single thread, median over n_rep repeats, on the Hes1 data and the six p53 cells.
% RI-SINDy is timed for the fit (K_max = 60) and with the convergence check (K = 100).
clear; clc;
root = fullfile(fileparts(mfilename('fullpath')), '..', '..');
addpath(genpath(fullfile(root, 'src')));
addpath(fullfile(root, 'paper', 'shared'));
maxNumCompThreads(1);  rng(42);  n_rep = 5;  lambda = 0.05;
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
labels = {'RI-SINDy (+conv. check)', 'RI loop, LS Hill', 'Bounded SINDy', 'Hill removed', 'Ensemble-SINDy', ...
          'Nullcline-SINDy', 'SR3, K0 n search', 'SR3, K0 n fixed', 'Traditional SINDy'};
S = {};  % rows: dataset, secs (n_rep x 9), RI fit without check

% Hes1
dt = 0.05;  hd = fullfile(root, 'Hes1 Data');
M = readmatrix(fullfile(hd, 'interpmRNAData.csv'));  P = readmatrix(fullfile(hd, 'interpHes1Data.csv'));
t = linspace(0, 15, numel(M))';  N = round(0.9*numel(t));  X = [M, P];
dX = [smooth_derivative(M, dt, 3, 11), smooth_derivative(P, dt, 3, 11)];
lib = @(m, p, d, k0, n) [ones(size(m)), m, m.^2, p, p.^2, 1 ./ (1 + (max(d, 0)/k0).^n)];
lb = {[0, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf]};  ub = {[0, -log(2)/(24.1/60), 0, 0, 0], [0, inf, inf, -log(2)/(22.3/60), 0]};
S(end+1,:) = {'Hes1', time_all(t(1:N), X(1:N,:), dX(1:N,:), lib, 2, 0.25, 2.7, 9, lb, ub, [6 0], lambda, ri_opts, ...
              struct('start', [1.5 4], 'p_lb', [0.5 1], 'p_ub', [10 20]), n_rep)};

% p53 cells
lib = @(x, y, d, k0, n) [ones(size(x)), x, x.^2, y, y.^2, x.*y, max(d,0).^n ./ (k0^n + max(d,0).^n)];
for c = 1:6
    A = readmatrix(fullfile(root, 'p53 Data', sprintf('p53_cell%d.csv', c)));  t = (0:dt:A(end,1))';
    x = max(interp1(A(:,1), sgolayfilt(A(:,2), 3, 7), t, 'spline'), 0);  y = max(interp1(A(:,1), sgolayfilt(A(:,3), 3, 7), t, 'spline'), 0);
    dX = [smooth_derivative(x, dt, 3, 11), smooth_derivative(y, dt, 3, 11)];
    lb = {[0, -inf, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf, -inf]};
    ub = {[inf, 0, 0, 0, 0, -log(2)/(0.5*mean(y))], [0, inf, inf, -log(2)/0.5, 0, 0]};
    S(end+1,:) = {sprintf('p53 cell %d', c), time_all(t, [x y], dX, lib, 1, 1.0, 0.4, 4, lb, ub, [0 7], lambda, ri_opts, ...
                  struct('start', [0.5 2], 'p_lb', [0.05 1], 'p_ub', [1 10]), n_rep)}; %#ok<SAGROW>
end

% report
fprintf('CPU: %s | MATLAB threads: %d | %d repeats, median\n', getenv('PROCESSOR_IDENTIFIER'), maxNumCompThreads, n_rep);
T = cellfun(@(s) median(s, 1), S(:,2), 'UniformOutput', false);  T = vertcat(T{:});
R = T ./ T(:,3);
fprintf('%-26s %14s %14s %16s\n', 'method', 'x bounded SINDy', '(range)', 'seconds (median)');
fprintf('%-26s %14.1f %6.1f-%-7.1f %16.4f\n', 'RI-SINDy (fit only, K=60)', median(R(:,10)), min(R(:,10)), max(R(:,10)), median(T(:,10)));
for m = 1:9
    fprintf('%-26s %14.1f %6.1f-%-7.1f %16.4f\n', labels{m}, median(R(:,m)), min(R(:,m)), max(R(:,m)), median(T(:,m)));
end
fprintf('(ratio = median over datasets of the per-dataset median time / bounded SINDy time; range over datasets)\n');

%% Local functions
function secs = time_all(t, X, dX, lib, dvar, tau, k0, n, lb, ub, reg_col, lambda, ri_opts, sr3, n_rep)
    secs = zeros(n_rep, 10);
    Theta = lib(X(:,1), X(:,2), get_delayed(t, X(:,dvar), tau), k0, n);
    for r = 1:n_rep
        R = fit_all_methods(t, X, dX, lib, dvar, tau, k0, n, lb, ub, reg_col, lambda, ri_opts, 100, sr3, true(1, 9));
        secs(r, 1:9) = R.secs;
        tic;  fit_risindy(Theta, dX, lb, ub, reg_col, 'drift', ri_opts, 0);  secs(r, 10) = toc;
    end
end
