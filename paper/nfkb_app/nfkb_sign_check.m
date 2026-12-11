%% NF-kB data: is the sign bound xi_R >= 0 ever active? (Section 2.4)
% dx/dt = terms of [1, x, x^2, y, y^2, x*y]
% dy/dt = terms of [1, x, x^2, y, y^2, x*y] + xi_R*H(x(t - tau)),   H(u) = u^n/(K0^n + u^n)
% RI-SINDy: the unclipped -D_B/D_R at convergence and its minimum over the passes.
% Bounded SINDy: the Hill coefficient refitted with its lower bound removed.
clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));  root = fullfile(thisDir, '..', '..');
addpath(genpath(fullfile(root, 'src')));
addpath(fullfile(root, 'paper', 'shared'));
dt = 0.02;  lambda = 0.05;  dvar = 1;  reg_col = [0, 7];
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
K_check = 100;
libfun_kn = @(x, y, d, k0, n) [ones(size(x)), x, x.^2, y, y.^2, x.*y, max(d,0).^n ./ (k0^n + max(d,0).^n)];
names = {'tnf', 'il1b'};
for c = 1:2, D{c} = nfkb_load(fullfile(root, 'NF-kB Data', ['nfkb_' names{c} '_raw.csv']), dt, true); end %#ok<SAGROW>

% [cell tau k0 n t_half_y t_half_x set]; set 1 central, 2 nine-method grid, 3 sensitivity grid
S = [];
for c = 1:2
    S(end+1,:) = [c 0.5 0.4 2 0.25 0.5 1]; %#ok<SAGROW>
    for k0 = [0.3 0.5], for n = [2 4 6], for hy = [1/6 0.25 0.5], for hx = [0.25 0.5 1]
        S(end+1,:) = [c 0.5 k0 n hy hx 2]; %#ok<SAGROW>
    end, end, end, end
    for a = [0.5 0.75 1.0 1.25], for n = [2 4 6], for k0 = [0.3 0.5], for hy = [1/6 0.25 0.5], for hx = [0.25 0.5 1]
        S(end+1,:) = [c a k0 n hy hx 3]; %#ok<SAGROW>
    end, end, end, end, end
end
nS = size(S, 1);  out = nan(nS, 5);   % [ok, raw final, raw min over passes, bounded Hill free, bounded Hill bounded]
for k = 1:nS
    c = S(k,1);  t = D{c}.t;  X = D{c}.X;  dXdt = D{c}.dX;
    Th = libfun_kn(X(:,1), X(:,2), get_delayed(t, X(:,1), S(k,2)), S(k,3), S(k,4));
    [lb, ub] = nfkb_bounds(X(:,2), S(k,6), S(k,5));
    [Xi, ~, ok] = fit_risindy(Th, dXdt, lb, ub, reg_col, 'drift', ri_opts, K_check);
    raw = -mean(Th(:,1:6) * Xi(1:6,2)) / mean(Th(:,7));
    rmin = inf;
    for K = [1:10 15:5:60]
        o = ri_opts;  o.n_iter = K;  XK = fit_risindy(Th, dXdt, lb, ub, reg_col, 'drift', o, 0);
        rmin = min(rmin, -mean(Th(:,1:6) * XK(1:6,2)) / mean(Th(:,7)));
    end
    hb_free = stlsq_bounded(Th, dXdt(:,2), [lb{2}, -inf], [ub{2}, inf], lambda, 7);
    hb      = stlsq_bounded(Th, dXdt(:,2), [lb{2}, 0],    [ub{2}, inf], lambda, 7);
    out(k,:) = [ok, raw, rmin, hb_free(7), hb(7)];
end
names_set = {'central', 'nine-method grid (108)', 'tau x n grid (432)'};
fprintf('NF-kB sign check (xi_R >= 0)\n');
fprintf('%-24s %6s %10s %22s %26s %28s\n', 'settings', 'fits', 'converged', 'RI raw < 0 (converged)', 'RI raw < 0 at any pass', 'bounded Hill < 0 if unbounded');
for s = 1:3
    w = S(:,7) == s;  okw = w & out(:,1) == 1;
    fprintf('%-24s %6d %10d %22d %26d %28d\n', names_set{s}, nnz(w), nnz(okw), nnz(okw & out(:,2) < 0), ...
            nnz(w & out(:,3) < 0), nnz(w & out(:,4) < 0));
end
fprintf('\nCentral setting, per cell: RI raw xi_R (converged?) | min over passes | bounded Hill free / bounded\n');
for k = find(S(:,7) == 1)'
    fprintf('  %-5s %8.3f (%d) | %8.3f | %8.3f / %8.3f\n', names{S(k,1)}, out(k,2), out(k,1), out(k,3), out(k,4), out(k,5));
end
fprintf('\nRange of RI raw xi_R over converged fits: [%.3f, %.3f]; min over passes, all fits: %.3f\n', ...
        min(out(out(:,1)==1,2)), max(out(out(:,1)==1,2)), min(out(:,3)));
fprintf('Range of bounded-SINDy Hill with the bound removed: [%.3f, %.3f]\n', min(out(:,4)), max(out(:,4)));
neg = out(:,3) < 0;
fprintf('\nFits with a negative unclipped value at some pass: %d, of which converged %d, not converged %d\n', ...
        nnz(neg), nnz(neg & out(:,1) == 1), nnz(neg & out(:,1) == 0));
fprintf('Non-converged fits: %d, of which with a negative pass %d\n', nnz(out(:,1) == 0), nnz(neg & out(:,1) == 0));
if any(neg & out(:,1) == 1)
    fprintf('Converged fits with a negative pass (cell tau K0 n thy thx set | final raw | min):\n');
    for k = find(neg & out(:,1) == 1)', fprintf('  %s | %.3f | %.3f\n', mat2str(S(k,:), 3), out(k,2), out(k,3)); end
end
