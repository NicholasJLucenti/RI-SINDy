%% Synthetic Hes1: sampling interval and misspecified Hill parameters (Table S3)
% dM/dt = -a*M + b/(1 + (P(t - tau)/K0)^n),   dP/dt = c*M - d*P
% RI-SINDy, the LS-Hill ablation and bounded SINDy on identical data, as hes1_twin_benchmark.m.
% Part A: sampling every 0.5 or 1 h. Part B: every method given a wrong n or K0.
clear; clc;
thisDir = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(thisDir, '..', '..', 'src')));
addpath(fullfile(thisDir, '..', '..', 'paper', 'shared'));
dt = 0.05;  lambda = 0.05;  T_sim = 120;  osc_frac = 0.2;  n_rep = 20;
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
sr3 = struct('start', [1.5 4], 'p_lb', [0.5 1], 'p_ub', [10 20]);   % unused (SR3 not run)
a = 1.8;  d = 1.8;  K0 = 2.7;  b = 20;  c = 4;
libfun_kn = @(m, p, dd, k0, n) [ones(size(m)), m, m.^2, p, p.^2, 1 ./ (1 + (max(dd, 0)/k0).^n)];

%% Part A: sampling interval
fprintf('PART A: sampling interval (exact structure, coefficient error %%, Hill error %%, sustained)\n');
truths = [3 0.7; 3 0.9; 5 0.4];
dts_l = [0.5 1.0];  nz_l = [0.05 0.10 0.20];  f_l = [1.0 0.9];
[I1, I2, I3, I4, I5] = ndgrid(1:size(truths,1), 1:2, 1:3, 1:2, 1:n_rep);  J = [I1(:) I2(:) I3(:) I4(:) I5(:)];
nJ = size(J, 1);  out = nan(nJ, 3, 5);   % method x [exact, cerr, herr, sust, ampP]
parfor j = 1:nJ
    rs = RandStream('Threefry', 'Seed', 123);  rs.Substream = j;  RandStream.setGlobalStream(rs);
    n = truths(J(j,1),1);  tau = truths(J(j,1),2);  dts = dts_l(J(j,2));  nz = nz_l(J(j,3));  f = f_l(J(j,4));
    Xi_true = zeros(6, 2);  Xi_true([2 6], 1) = [-a; b];  Xi_true([2 4], 2) = [c; -d];
    lb = {[0, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf]};  ub = {[0, -f*a, 0, 0, 0], [0, inf, inf, -f*d, 0]};
    [tg, X, dXdt, Xc] = make_twin(a, b, c, d, K0, n, tau, 12, dts, dt, nz);
    R = fit_all_methods(tg, X, dXdt, libfun_kn, 2, tau, K0, n, lb, ub, [6 0], lambda, ri_opts, 100, sr3, logical([1 1 1 0 0 0 0 0 0]));
    o = nan(3, 5);
    for q = 1:3
        if ~R.ok(q), o(q,:) = [0 NaN NaN 0 NaN]; continue; end
        Xi = R.Xi{q};  s = score_model(simulate(Xi, @(u, v, w) libfun_kn(u, v, w, K0, n), tg, X, 2, tau, dt, T_sim, [0 0]), Xc, dt, osc_frac);
        o(q,:) = [isequal(Xi ~= 0, Xi_true ~= 0), 100*norm(Xi - Xi_true, 'fro')/norm(Xi_true, 'fro'), 100*(Xi(6,1) - b)/b, s.sustained, s.amp(2)];
    end
    out(j,:,:) = o;
end
fprintf('%2s %4s %4s %4s %3s | %-26s | %-26s | %-26s\n', 'n', 'tau', 'dts', 'nz', 'f', 'RI: ex cerr  herr sust', 'LS-Hill: ex cerr herr sust', 'bounded: ex cerr herr sust');
for i1 = 1:size(truths,1), for i2 = 1:2, for i3 = 1:3, for i4 = 1:2
    k = J(:,1) == i1 & J(:,2) == i2 & J(:,3) == i3 & J(:,4) == i4;
    str = cell(1, 3);
    for q = 1:3
        v = squeeze(out(k, q, :));
        str{q} = sprintf('%3.0f%% %5.1f %+6.1f %3.0f%%', 100*mean(v(:,1)), mean(v(:,2), 'omitnan'), mean(v(:,3), 'omitnan'), 100*mean(v(:,4)));
    end
    fprintf('%2d %4.2f %4.2f %3.0f%% %3.1f | %-26s | %-26s | %-26s\n', truths(i1,1), truths(i1,2), dts_l(i2), 100*nz_l(i3), f_l(i4), str{:});
end, end, end, end

%% Part B: misspecified Hill parameters
fprintf('\nPART B: Hill exponent / K0 given to every method differs from the truth\n');
C = [9 0.3 9 2.7; 9 0.3 8 2.7; 9 0.3 7 2.7; 9 0.3 6 2.7; 9 0.3 5 2.7; 9 0.3 9 3.0; 9 0.3 9 2.4; 6 0.3 5 2.7; 6 0.3 6 3.3];
nz_l = [0.05 0.10];  f_l = [1.0 0.9];
[I1, I3, I4, I5] = ndgrid(1:size(C,1), 1:2, 1:2, 1:n_rep);  J = [I1(:) I3(:) I4(:) I5(:)];
nJ = size(J, 1);  out = nan(nJ, 3, 5);   % method x [exact, rel L2, |level P|, sust, ampP]
parfor j = 1:nJ
    rs = RandStream('Threefry', 'Seed', 321);  rs.Substream = j;  RandStream.setGlobalStream(rs);
    n = C(J(j,1),1);  tau = C(J(j,1),2);  nL = C(J(j,1),3);  kL = C(J(j,1),4);  nz = nz_l(J(j,2));  f = f_l(J(j,3));
    bb = b;  cc = c;  if n == 9, bb = 10; cc = 2; end
    Xi_true = zeros(6, 2);  Xi_true([2 6], 1) = [-a; bb];  Xi_true([2 4], 2) = [cc; -d];
    lb = {[0, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf]};  ub = {[0, -f*a, 0, 0, 0], [0, inf, inf, -f*d, 0]};
    [tg, X, dXdt, Xc] = make_twin(a, bb, cc, d, K0, n, tau, 12, 0.5, dt, nz);
    R = fit_all_methods(tg, X, dXdt, libfun_kn, 2, tau, kL, nL, lb, ub, [6 0], lambda, ri_opts, 100, sr3, logical([1 1 1 0 0 0 0 0 0]));
    o = nan(3, 5);
    for q = 1:3
        if ~R.ok(q), o(q,:) = [0 NaN NaN 0 NaN]; continue; end
        Xi = R.Xi{q};  s = score_model(simulate(Xi, @(u, v, w) libfun_kn(u, v, w, kL, nL), tg, X, 2, tau, dt, T_sim, [0 0]), Xc, dt, osc_frac);
        o(q,:) = [isequal(Xi ~= 0, Xi_true ~= 0), s.rel_sys, abs(s.level(2)), s.sustained, s.amp(2)];
    end
    out(j,:,:) = o;
end
fprintf('%-24s %3s %3s | %-30s | %-30s | %-30s\n', 'truth / given', 'nz', 'f', 'RI: ex relL2 lvl sust amp', 'LS-Hill', 'bounded');
for i1 = 1:size(C,1), for i3 = 1:2, for i4 = 1:2
    k = J(:,1) == i1 & J(:,2) == i3 & J(:,3) == i4;  str = cell(1, 3);
    for q = 1:3
        v = squeeze(out(k, q, :));
        str{q} = sprintf('%3.0f%% %5.2f %4.2f %3.0f%% %4.2f', 100*mean(v(:,1)), mean(v(:,2), 'omitnan'), mean(v(:,3), 'omitnan'), 100*mean(v(:,4)), mean(v(:,5), 'omitnan'));
    end
    fprintf('n%d tau%.1f | n%d K0 %.1f   %3.0f%% %3.1f | %-30s | %-30s | %-30s\n', C(i1,1), C(i1,2), C(i1,3), C(i1,4), 100*nz_l(i3), f_l(i4), str{:});
end, end, end
