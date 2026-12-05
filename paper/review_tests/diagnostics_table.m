%% =========================================================================
%  Assumption diagnostics and library conditioning for every dataset
%  For every dataset, with the exact library and settings of its paper script:
%   - window length in periods (autocorrelation period of the first state)
%   - drift: |mean(dx/dt)| / SD(dx/dt) per state (drift balance assumes ~0)
%     and net change over the window / range
%   - D_R ratio: mean(H) / RMS(H) of the regulatory column. Scale-free
%     (RI-SINDy normalizes columns); 1 = constant column, -> 0 = spiky or
%     near-zero mean (Cond 3 violated). Also D_R / SE(D_R), SE from block means.
%   - conditioning: cond of the unit-norm library without / with the Hill
%     column (absolute and ratio)
%   - Hill collinearity: R^2 of the Hill column regressed on the polynomial
%     block, and its variance inflation factor VIF = 1 / (1 - R^2)
%     (the variance of a regressed Hill coefficient is VIF x larger than if
%     the column were orthogonal to the polynomial block)
% =========================================================================
clear; clc;
root = fullfile(fileparts(mfilename('fullpath')), '..', '..');   % paper/review_tests -> repo root
addpath(genpath(fullfile(root, 'src')));
rows = {};

% ---- Hes1 (hes1_risindy.m) ----
dt = 0.05;  hd = fullfile(root, 'Hes1 Data');
M = readmatrix(fullfile(hd, 'interpmRNAData.csv'));  P = readmatrix(fullfile(hd, 'interpHes1Data.csv'));
t = linspace(0, 15, numel(M))';  N = round(0.9*numel(t));
dX = [smooth_derivative(M, dt, 3, 11), smooth_derivative(P, dt, 3, 11)];
H = 1 ./ (1 + (max(get_delayed(t, P, 0.25), 0)/2.7).^9);
B = [ones(size(M)), M, M.^2, P, P.^2];
rows(end+1,:) = {'Hes1 (real)', t(1:N), [M(1:N) P(1:N)], dX(1:N,:), B(1:N,:), H(1:N)};

% ---- p53 cells (p53_risindy.m) ----
dt = 0.05;
for c = 1:6
    A = readmatrix(fullfile(root, 'p53 Data', sprintf('p53_cell%d.csv', c)));
    t = (0:dt:A(end,1))';
    x = max(interp1(A(:,1), sgolayfilt(A(:,2), 3, 7), t, 'spline'), 0);
    y = max(interp1(A(:,1), sgolayfilt(A(:,3), 3, 7), t, 'spline'), 0);
    dX = [smooth_derivative(x, dt, 3, 11), smooth_derivative(y, dt, 3, 11)];
    d = max(get_delayed(t, x, 1.0), 0);  H = d.^4 ./ (0.4^4 + d.^4);
    rows(end+1,:) = {sprintf('p53 cell %d', c), t, [x y], dX, [ones(size(x)), x, x.^2, y, y.^2, x.*y], H}; %#ok<SAGROW>
end

% ---- NF-kB cells (nfkb_data_comparisons.m, central tau 0.5, K0 0.4, n 4) ----
nm = {'tnf', 'il1b'};
for c = 1:2
    D = prep(fullfile(root, 'NF-kB Data', ['nfkb_' nm{c} '_raw.csv']), 0.02, true);
    x = D.X(:,1);  y = D.X(:,2);  d = max(get_delayed(D.t, x, 0.5), 0);  H = d.^4 ./ (0.4^4 + d.^4);
    rows(end+1,:) = {['NF-kB ' nm{c}], D.t, D.X, D.dX, [ones(size(x)), x, x.^2, y, y.^2, x.*y], H}; %#ok<SAGROW>
end

% ---- synthetic twins, noise-free, as sampled in their benchmarks ----
for tw = {[9 10 2], [5 20 4]}
    q = tw{1};  [t, X, dX] = hes1_twin(1.8, q(2), q(3), 1.8, 2.7, q(1), 0.3, 12, 0.5, 0.05);
    H = 1 ./ (1 + (max(get_delayed(t, X(:,2), 0.3), 0)/2.7).^q(1));
    rows(end+1,:) = {sprintf('Hes1 twin n=%d', q(1)), t, X, dX, [ones(size(t)), X, X.^2], H}; %#ok<SAGROW>
end
for tw = {[8 1], [4 1]}                          % cellcycle_product_activation.m truths
    q = tw{1};  [t, X, dX] = cc_twin(1, 5, 5, 1, 1, q(1), q(2), 16, 0.25, 0.02);
    d = max(get_delayed(t, X(:,1), q(2)), 0);  H = (1 - X(:,2)) .* d.^q(1) ./ (1 + d.^q(1));
    rows(end+1,:) = {sprintf('cell-cycle n=%d', q(1)), t, X, dX, [ones(size(t)), X(:,1), X(:,1).^2, X(:,2), X(:,2).^2, X(:,1).*X(:,2)], H}; %#ok<SAGROW>
end

% ---- print ----
fprintf('%-14s %7s %13s %13s %8s %9s %9s %9s %7s %7s %7s\n', 'dataset', 'periods', 'drift x,y', 'net chg x,y', ...
        'DR/RMS', 'DR/SE', 'cond B', 'cond B+H', 'ratio', 'R2(H)', 'VIF');
for i = 1:size(rows, 1)
    [nmI, t, X, dX, B, H] = rows{i,:};
    dt = t(2) - t(1);
    u = X(:,1) - mean(X(:,1));  [ac, lg] = xcorr(u, numel(u)-1, 'coeff');  ac = ac(lg > 0);  lg = lg(lg > 0);
    z = find(ac < 0, 1);  per = NaN;  if ~isempty(z), [~, k] = max(ac(z:end));  per = lg(z+k-1)*dt; end
    drift = abs(mean(dX, 1)) ./ std(dX, 0, 1);
    net = abs(X(end,:) - X(1,:)) ./ (max(X) - min(X));
    nb = max(floor(numel(H) / max(round(per/dt), 1)), 2);  bm = arrayfun(@(k) mean(H((k-1)*floor(numel(H)/nb)+1 : k*floor(numel(H)/nb))), 1:nb);
    dr_se = mean(H) / (std(bm) / sqrt(nb));
    BN = B ./ vecnorm(B);  BHN = [B, H] ./ vecnorm([B, H]);
    beta = B \ H;  R2 = 1 - sum((H - B*beta).^2) / sum((H - mean(H)).^2);
    fprintf('%-14s %7.1f %6.3f,%6.3f %6.2f,%6.2f %8.2f %9.1f %9.1f %9.1f %7.2f %7.3f %7.1f\n', nmI, t(end)/per, drift, net, ...
            abs(mean(H))/sqrt(mean(H.^2)), dr_se, cond(BN), cond(BHN), cond(BHN)/cond(BN), R2, 1/(1-R2));
end
fprintf('(drift: |mean dx/dt| / SD dx/dt; net chg: |x(end) - x(1)| / range; DR/RMS: mean(H)/RMS(H);\n');
fprintf(' DR/SE: mean(H) over its standard error from one-period block means; R2(H), VIF: Hill column on the polynomial block)\n');

function Dc = prep(fn, dt, drop_spike)
    T = readtable(fn, 'TextType', 'string');
    r = T(T.species == "p65_NT", :);  g = T(T.species == "IkBa_pct", :);
    tm = (0:5:795)';
    x = interp1(r.time_min, r.value, tm, 'linear', 'extrap');  y = interp1(g.time_min, g.value, tm, 'linear', 'extrap') / 100;
    if drop_spike
        [~, ip] = max(x(tm < 100));  [~, it] = min(x(ip:ip+30));  i0 = ip + it - 1;
        tm = tm(i0:end) - tm(i0);  x = x(i0:end);  y = y(i0:end);
    end
    x = sgolayfilt(x, 3, 7);  y = sgolayfilt(y, 3, 7);
    x = (x - min(x)) / (max(x) - min(x));  y = (y - min(y)) / (max(y) - min(y));
    th = tm / 60;  t = (0:dt:th(end))';
    Dc.t = t;  Dc.X = max([interp1(th, x, t, 'spline'), interp1(th, y, t, 'spline')], 0);
    Dc.dX = [smooth_derivative(Dc.X(:,1), dt, 3, 11), smooth_derivative(Dc.X(:,2), dt, 3, 11)];
end

function [tg, X, dX] = hes1_twin(a, b, c, d, K0, n, tau, T, dts, dt)
    h = 0.0025;  N = round(T/h) + 1;  t = (0:N-1)'*h;  L = round(tau/h);
    M = zeros(N,1);  P = M;  M(1) = 0.7;  P(1) = 1.0;
    for k = 2:N
        if k-1-L >= 1, Pd = P(k-1-L); else, Pd = P(1); end
        M(k) = M(k-1) + h*(-a*M(k-1) + b/(1 + (Pd/K0)^n));  P(k) = P(k-1) + h*(c*M(k-1) - d*P(k-1));
    end
    ts = (0:dts:T)';  tg = (0:dt:T)';
    X = [interp1(ts, interp1(t, M, ts), tg, 'spline'), interp1(ts, interp1(t, P, ts), tg, 'spline')];
    dX = [smooth_derivative(X(:,1), dt, 3, 11), smooth_derivative(X(:,2), dt, 3, 11)];
end

function [tg, X, dX] = cc_twin(ks, kd, ka, d, K0, n, tau, T, dts, dt)
    % dx/dt = ks - kd x y,  dy/dt = ka (1 - y) H(x(t - tau)) - d y  (cellcycle_product_activation.m)
    h = 0.001;  T0 = 40;  N = round((T0 + T)/h) + 1;  L = round(tau/h);
    x = zeros(N,1);  y = x;  x(1) = 0.5;  y(1) = 0.2;
    for k = 2:N
        if k-1-L >= 1, xd = x(k-1-L); else, xd = x(1); end
        x(k) = x(k-1) + h*(ks - kd*x(k-1)*y(k-1));  y(k) = y(k-1) + h*(ka*(1 - y(k-1))*xd^n/(K0^n + xd^n) - d*y(k-1));
    end
    t = (0:N-1)'*h - T0;  keep = t >= -1e-9;  t = t(keep);  x = x(keep);  y = y(keep);
    ts = (0:dts:T)';  tg = (0:dt:T)';
    X = [interp1(ts, interp1(t, x, ts), tg, 'spline'), interp1(ts, interp1(t, y, ts), tg, 'spline')];
    dX = [smooth_derivative(X(:,1), dt, 3, 11), smooth_derivative(X(:,2), dt, 3, 11)];
end
