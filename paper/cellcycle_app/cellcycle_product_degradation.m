%% Cell-cycle oscillator with a product Hill term, degradation form (Table S4)
% dx/dt = ks - kd*x*H(y(t - tau)),   H(u) = u^n/(K0^n + u^n)
% dy/dt = c*x - d*y
% x is cyclin B1-Cdk1 and y the APC/C activity (Yang & Ferrell 2013).
clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(thisDir, '..', '..', 'src')));
addpath(fullfile(thisDir, '..', '..', 'paper', 'shared'));

%% Settings
rng(42);
noise_list = [0 0.02 0.05 0.10];  n_rep = 10;  f_prior = 0.9;
dt = 0.02;  dt_sample = 0.25;  T_obs = 16;  lambda = 0.05;  T_sim = 120;  osc_frac = 0.2;
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
K_check = 100;  sr3 = struct('start', [1.5 4], 'p_lb', [0.3 1], 'p_ub', [3 20]);
ks = 1;  kd = 5;  c = 1;  d = 2;  K0 = 1;
truths = struct('n', {8, 4}, 'tau', {0.5, 0.8}, 'label', {'n = 8, tau = 0.5', 'n = 4, tau = 0.8'});
reg_col = [7, 0];  dvar = 2;
% the Hill column enters with a minus sign so that kd >= 0
libfun_kn = @(x, y, dd, k0, n) [ones(size(x)), x, x.^2, y, y.^2, x.*y, -x .* max(dd,0).^n ./ (k0^n + max(dd,0).^n)];
labels = {'RI-SINDy', 'RI loop, LS Hill', 'Bounded SINDy', 'Hill removed', 'Ensemble-SINDy', ...
          'Nullcline-SINDy', 'SR3, K0 n search', 'SR3, K0 n fixed', 'Traditional SINDy'};
n_m = 9;  nL = numel(noise_list);  nT = numel(truths);

%% Fit every method on each truth and noise level
fields = {'exact', 'exactx', 'spur', 'cerr', 'herr', 'rel', 'sust', 'secs', 'conv'};
for k = 1:numel(fields), Q.(fields{k}) = nan(nT, nL, n_m, n_rep); end
for it = 1:nT
    tr = truths(it);
    Xi_true = zeros(7, 2);  Xi_true([1 7], 1) = [ks; kd];  Xi_true([2 4], 2) = [c; -d];
    for l = 1:nL
        for r = 1:n_rep
            if noise_list(l) == 0 && r > 1, break; end
            [tg, X, dXdt, Xc] = make_cc(ks, kd, c, d, K0, tr.n, tr.tau, T_obs, dt_sample, dt, noise_list(l));
            lb = {[0, -inf, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf, -inf]};
            ub = {[inf, 0, 0, 0, 0, 0], [0, inf, inf, -f_prior*d, 0, 0]};
            R = fit_all_methods(tg, X, dXdt, libfun_kn, dvar, tr.tau, K0, tr.n, lb, ub, reg_col, lambda, ri_opts, K_check, sr3, true(1, n_m));
            for m = 1:n_m
                Q.conv(it,l,m,r) = R.ok(m);
                if ~R.ok(m), continue; end
                Xi = R.Xi{m};  lib = @(u, v, w) libfun_kn(u, v, w, R.k0(m), R.n(m));
                s = score_model(simulate(Xi, lib, tg, X, dvar, tr.tau, dt, T_sim, R.off(m,:)), Xc, dt, osc_frac);
                st = Xi_true ~= 0;  si = Xi ~= 0;
                Q.exact(it,l,m,r) = isequal(si, st);  Q.exactx(it,l,m,r) = isequal(si(:,1), st(:,1));
                Q.spur(it,l,m,r) = nnz(si & ~st);
                Q.cerr(it,l,m,r) = 100*norm(Xi - Xi_true, 'fro') / norm(Xi_true, 'fro');
                Q.herr(it,l,m,r) = 100*(Xi(7,1) - kd) / kd;
                Q.rel(it,l,m,r) = s.rel_sys;  Q.sust(it,l,m,r) = s.sustained;  Q.secs(it,l,m,r) = R.secs(m);
            end
        end
        fprintf('%s, noise %.0f%% done\n', tr.label, 100*noise_list(l));
    end
end

%% Print results
ms = @(v) sprintf('%.2f+/-%.2f', mean(v(:), 'omitnan'), std(v(:), 'omitnan'));
pc = @(v) sprintf('%.0f%%', 100*mean(v(:), 'omitnan'));
for it = 1:nT
    fprintf('\n=== Truth %s: dx/dt = %g - %g x H(y(t-tau)), dy/dt = %g x - %g y; %d realizations ===\n', truths(it).label, ks, kd, c, d, n_rep);
    fprintf('%-18s %6s %8s %8s %11s %14s %14s %13s %6s %7s\n', 'method', 'noise', 'exact', 'exact x', 'spurious', 'coef err %', 'kd err %', 'rel L2 sys', 'sust', 's/fit', 'conv');
    for m = 1:n_m
        for l = 1:nL
            g = @(f) squeeze(Q.(f)(it,l,m,:));
            fprintf('%-18s %5.0f%% %8s %8s %11s %14s %14s %13s %6s %7.2f %5s\n', labels{m}, 100*noise_list(l), pc(g('exact')), pc(g('exactx')), ...
                    ms(g('spur')), ms(g('cerr')), ms(g('herr')), ms(g('rel')), pc(g('sust')), mean(g('secs'), 'omitnan'), pc(g('conv')));
        end
    end
end

%% Local functions
function [tg, X, dXdt, Xc] = make_cc(ks, kd, c, d, K0, n, tau, T, dt_sample, dt, noise)
    h = 0.001;  T0 = 40;  N = round((T0 + T)/h) + 1;  L = round(tau/h);
    x = zeros(N,1);  y = x;  x(1) = 0.5;  y(1) = 0.5;
    for k = 2:N
        if k-1-L >= 1, yd = y(k-1-L); else, yd = y(1); end
        x(k) = x(k-1) + h*(ks - kd*x(k-1)*yd^n/(K0^n + yd^n));
        y(k) = y(k-1) + h*(c*x(k-1) - d*y(k-1));
    end
    t = (0:N-1)'*h - T0;  keep = t >= -1e-9;  t = t(keep);  x = x(keep);  y = y(keep);   % drop the transient
    ts = (0:dt_sample:T)';  tg = (0:dt:T)';
    xs = interp1(t, x, ts);  ys = interp1(t, y, ts);
    X  = [interp1(ts, xs + noise*std(xs)*randn(size(xs)), tg, 'spline'), interp1(ts, ys + noise*std(ys)*randn(size(ys)), tg, 'spline')];
    Xc = [interp1(t, x, tg), interp1(t, y, tg)];
    dXdt = [smooth_derivative(X(:,1), dt, 3, 11), smooth_derivative(X(:,2), dt, 3, 11)];
end
