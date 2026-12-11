%% p53-Mdm2 data: is the oscillation result stable across observation windows?
% dx/dt = terms of [1, x, x^2, y, y^2, x*y]
% dy/dt = terms of [1, x, x^2, y, y^2, x*y] + xi_R*H(x(t - tau)),   H(u) = u^n/(K0^n + u^n)
% RI-SINDy, the LS-Hill ablation and bounded SINDy on every whole-period sub-window of 2-4
% periods, start moved by 1/4 period. Derivatives come from the full series. No random numbers.
clear; clc;
root = fullfile(fileparts(mfilename('fullpath')), '..', '..');
addpath(genpath(fullfile(root, 'src')));
addpath(fullfile(root, 'paper', 'shared'));
dataDir = fullfile(root, 'p53 Data');
n_cells = 6;  dt = 0.05;  sg_window = 7;
tau = 1.0;  hill_k0 = 0.4;  hill_n = 4;  t_half_mdm2 = 0.5;  t_half_p53 = 0.5;  lambda = 0.05;
T_sim = 120;  osc_frac = 0.2;  K_check = 100;
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
sr3 = struct('start', [0.5 2], 'p_lb', [0.05 1], 'p_ub', [1 10]);
reg_col = [0, 7];  dvar = 1;
libfun_kn = @(x, y, d, k0, n) [ones(size(x)), x, x.^2, y, y.^2, x.*y, max(d,0).^n ./ (k0^n + max(d,0).^n)];
libfun = @(x, y, d) libfun_kn(x, y, d, hill_k0, hill_n);
bnd = @(y) deal({[0, -inf, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf, -inf]}, ...
                {[inf, 0, 0, 0, 0, -log(2)/(t_half_p53*mean(y))], [0, inf, inf, -log(2)/t_half_mdm2, 0, 0]});
L_list = [2 3 4];  step = 0.25;  use = logical([1 1 1 0 0 0 0 0 0]);  mid = [1 2 3];
mname = {'RI-SINDy', 'LS-Hill', 'Bounded'};

%% Windows
W = [];   % rows: cell, L, start (h), length (h)
D = cell(1, n_cells);  per = zeros(1, n_cells);
for c = 1:n_cells
    A = readmatrix(fullfile(dataDir, sprintf('p53_cell%d.csv', c)));  t = (0:dt:A(end,1))';
    X = max([interp1(A(:,1), sgolayfilt(A(:,2), 3, sg_window), t, 'spline'), ...
             interp1(A(:,1), sgolayfilt(A(:,3), 3, sg_window), t, 'spline')], 0);
    D{c} = struct('t', t, 'X', X, 'dX', [smooth_derivative(X(:,1), dt, 3, 11), smooth_derivative(X(:,2), dt, 3, 11)]);
    s = score_model(X, X, dt, osc_frac);  per(c) = s.period;
    for L = L_list
        Tw = round(L*per(c)/dt)*dt;
        for t0 = 0:step*per(c):(t(end) - Tw + 1e-9)
            W(end+1,:) = [c, L, round(t0/dt)*dt, Tw]; %#ok<SAGROW>
        end
    end
end
fprintf('data periods (h): %s\n', sprintf('%.2f ', per));
fprintf('%d windows\n', size(W,1));

%% Fits
nW = size(W,1);  out = nan(nW, 4*3);   % per method: ok, exact {y,H}, Hill share, sustained
parfor w = 1:nW
    c = W(w,1);  t = D{c}.t;  i0 = round(W(w,3)/dt) + 1;  i1 = i0 + round(W(w,4)/dt);
    if i1 > numel(t), continue; end
    X = D{c}.X(i0:i1,:);  dX = D{c}.dX(i0:i1,:);  ts = (0:size(X,1)-1)'*dt;
    [lb, ub] = bnd(X(:,2));
    R = fit_all_methods(ts, X, dX, libfun_kn, dvar, tau, hill_k0, hill_n, lb, ub, reg_col, lambda, ri_opts, K_check, sr3, use);
    Th = libfun(X(:,1), X(:,2), get_delayed(ts, X(:,1), tau));
    e = nan(1, 12);
    for q = 1:3
        m = mid(q);  e(4*q-3) = R.ok(m);
        if ~R.ok(m), continue; end
        Xi = R.Xi{m};
        e(4*q-2) = isequal(Xi(:,2) ~= 0, logical([0 0 0 1 0 0 1])');
        e(4*q-1) = hill_share(Th, Xi(:,2), 7);
        Xs = simulate(Xi, libfun, ts, X, dvar, tau, dt, T_sim, [0 0]);
        s = score_model(Xs, X, dt, osc_frac);  e(4*q) = s.sustained;
    end
    out(w,:) = e;
end

%% Summary
fprintf('\nper cell and window length: %% of windows (non-converged count as failure)\n');
fprintf('%-4s %2s %4s | %-34s | %-34s | %-34s\n', 'cell', 'L', 'nwin', 'RI: conv {y,H} share sust', 'LS-Hill', 'Bounded');
for c = 1:n_cells
    for L = [L_list 0]
        if L == 0, k = W(:,1) == c; else, k = W(:,1) == c & W(:,2) == L; end
        v = out(k,:);  s = cell(1,3);
        for q = 1:3
            okq = v(:,4*q-3) == 1;  ex = v(:,4*q-2);  ex(~okq) = 0;  su = v(:,4*q);  su(~okq) = 0;
            s{q} = sprintf('%4.0f%% %4.0f%% %5.2f %4.0f%%', 100*mean(okq), 100*mean(ex), mean(v(okq,4*q-1)), 100*mean(su));
        end
        lab = num2str(L);  if L == 0, lab = 'all'; end
        fprintf('%-4d %3s %4d | %-34s | %-34s | %-34s\n', c, lab, nnz(k), s{:});
    end
end
fprintf('\ncells with sustained oscillation in at least half of their windows (all lengths):\n');
for q = 1:3
    nc = 0;
    for c = 1:n_cells
        v = out(W(:,1) == c, :);  su = v(:,4*q);  su(v(:,4*q-3) ~= 1) = 0;  nc = nc + (mean(su) >= 0.5);
    end
    fprintf('  %-9s %d of %d\n', mname{q}, nc, n_cells);
end
fprintf('\npooled over all %d windows (non-converged = failure) / over converged fits only:\n', nW);
for q = 1:3
    okq = out(:,4*q-3) == 1;  su = out(:,4*q);  su(~okq) = 0;  ex = out(:,4*q-2);  ex(~okq) = 0;
    fprintf('  %-9s converged %3.0f%%   sustained %3.0f%% / %3.0f%%   {y,H} %3.0f%% / %3.0f%%\n', mname{q}, 100*mean(okq), ...
            100*mean(su), 100*mean(su(okq)), 100*mean(ex), 100*mean(ex(okq)));
end
