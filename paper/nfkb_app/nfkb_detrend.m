%% NF-kB data: is the failure to oscillate caused by the net drift? (Section 3.4)
% dx/dt = terms of [1, x, x^2, y, y^2, x*y]
% dy/dt = terms of [1, x, x^2, y, y^2, x*y] + xi_R*H(x(t - tau)),   H(u) = u^n/(K0^n + u^n)
% Variants: V0 as in the paper, V1 whole p65 cycles, V2 linear trend removed, V3 both,
% V4 second half. Grid tau x n x IkBa half-life; five methods.
clear; clc;
root = fullfile(fileparts(mfilename('fullpath')), '..', '..');
addpath(genpath(fullfile(root, 'src')));
addpath(fullfile(root, 'paper', 'shared'));
rng(1);
dt = 0.02;  hill_k0 = 0.4;  t_half_x = 0.5;  lambda = 0.05;  T_sim = 40;  osc_frac = 0.2;
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
K_check = 100;  sr3 = struct('start', [0.4 2], 'p_lb', [0.05 1], 'p_ub', [1.5 20]);
names = {'tnf', 'il1b'};  reg_col = [0, 7];  dvar = 1;
libfun_kn = @(x, y, d, k0, n) [ones(size(x)), x, x.^2, y, y.^2, x.*y, max(d,0).^n ./ (k0^n + max(d,0).^n)];
use = logical([1 1 1 0 1 0 0 0 1]);  mids = find(use);
mlab = {'RI-SINDy','LS-Hill','Bounded','','Ensemble','','','','Traditional'};
vlab = {'V0 paper', 'V1 whole', 'V2 detrend', 'V3 detr+whole', 'V4 late half'};
tau_l = [0.5 0.75];  n_l = [2 4];  thy_l = [0.25 0.5];
res = [];   % cell, variant, tau, n, thy, method, ok, exact{y,H}, share, sustained, period, data period, rmse
for c = 1:2
    fn = fullfile(root, 'NF-kB Data', ['nfkb_' names{c} '_raw.csv']);
    for v = 1:5
        Dc = prep_v(fn, dt, v);  t = Dc.t;  X = Dc.X;  dX = Dc.dX;
        Sd = score_model(X, X, dt, osc_frac);
        fprintf('cell %-4s %-14s window %5.1f h, data period %.2f h, net change / range: p65 %+.2f, IkBa %+.2f\n', ...
                names{c}, vlab{v}, t(end), Sd.period, Dc.drift);
        for tau = tau_l, for n = n_l, for thy = thy_l
            lb = {[0, -inf, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf, -inf]};
            ub = {[inf, 0, 0, 0, 0, -log(2)/(t_half_x*mean(X(:,2)))], [0, inf, inf, -log(2)/thy, 0, 0]};
            R = fit_all_methods(t, X, dX, libfun_kn, dvar, tau, hill_k0, n, lb, ub, reg_col, lambda, ri_opts, K_check, sr3, use);
            lf = @(a, b, d) libfun_kn(a, b, d, hill_k0, n);
            Th = lf(X(:,1), X(:,2), get_delayed(t, X(:,1), tau));
            for m = mids
                Xi = R.Xi{m};  row = [c v tau n thy m R.ok(m) nan nan 0 nan Sd.period nan];
                if R.ok(m)
                    s = score_model(simulate(Xi, lf, t, X, dvar, tau, dt, T_sim, [0 0]), X, dt, osc_frac);
                    row(8:13) = [isequal(Xi(:,2) ~= 0, logical([0 0 0 1 0 0 1])'), hill_share(Th, Xi(:,2), 7), s.sustained, s.period, Sd.period, mean(s.rmse)];
                end
                res(end+1,:) = row; %#ok<SAGROW>
            end
        end, end, end
    end
end
fprintf('\nover the 8 settings x 2 cells (16 fits per variant and method); conv, exact {y,H}, Hill share, sustained (all fits), median period of sustained fits\n');
fprintf('%-14s | %s\n', 'variant', strjoin(cellfun(@(s) sprintf('%-30s', s), mlab(mids), 'UniformOutput', false), ' | '));
for v = 1:5
    str = '';
    for m = mids
        k = res(:,2) == v & res(:,6) == m;  r = res(k,:);  okk = r(:,7) == 1;
        ex = r(:,8);  ex(~okk) = 0;
        str = [str sprintf('%3.0f%% %3.0f%% %4.2f %3.0f%% T%4.2f        | ', 100*mean(okk), 100*mean(ex), mean(r(okk,9)), 100*mean(r(:,10)), median(r(r(:,10)==1, 11)))]; %#ok<AGROW>
    end
    fprintf('%-14s | %s\n', vlab{v}, str);
end
fprintf('\nper cell, RI-SINDy vs bounded SINDy: sustained fits of 8\n');
for c = 1:2, for v = 1:5
    kr = res(:,1)==c & res(:,2)==v;  a = res(kr & res(:,6)==1, 10);  b = res(kr & res(:,6)==3, 10);
    fprintf('cell %-4s %-14s RI %d/8   bounded %d/8\n', names{c}, vlab{v}, sum(a), sum(b));
end, end

%% Local functions
function Dc = prep_v(fn, dt, v)
    % nfkb_load with the variant applied
    T = readtable(fn, 'TextType', 'string');
    r = T(T.species == "p65_NT", :);  g = T(T.species == "IkBa_pct", :);
    tm = (0:5:795)';
    x = interp1(r.time_min, r.value, tm, 'linear', 'extrap');  y = interp1(g.time_min, g.value, tm, 'linear', 'extrap') / 100;
    [~, ip] = max(x(tm < 100));  [~, it] = min(x(ip:ip+30));  i0 = ip + it - 1;
    tm = tm(i0:end) - tm(i0);  x = x(i0:end);  y = y(i0:end);
    if v == 5, h = floor(numel(tm)/2);  tm = tm(h:end) - tm(h);  x = x(h:end);  y = y(h:end); end
    if v == 3 || v == 4
        P = [tm, ones(size(tm))];  x = x - P*(P\x) + mean(x);  y = y - P*(P\y) + mean(y);
    end
    x = sgolayfilt(x, 3, 7);  y = sgolayfilt(y, 3, 7);
    if v == 2 || v == 4 || v == 5                       % end at the last p65 trough
        xs = sgolayfilt(x, 3, 11);  tr = find(xs(2:end-1) < xs(1:end-2) & xs(2:end-1) <= xs(3:end)) + 1;
        if v == 5, s0 = tr(1); else, s0 = 1; end
        tr = tr(tr > s0 + 6);  e = tr(end);
        tm = tm(s0:e) - tm(s0);  x = x(s0:e);  y = y(s0:e);
    end
    x = (x - min(x)) / (max(x) - min(x));  y = (y - min(y)) / (max(y) - min(y));
    th = tm / 60;  t = (0:dt:th(end))';
    Dc.t = t;  Dc.X = max([interp1(th, x, t, 'spline'), interp1(th, y, t, 'spline')], 0);
    Dc.dX = [smooth_derivative(Dc.X(:,1), dt, 3, 11), smooth_derivative(Dc.X(:,2), dt, 3, 11)];
    Dc.drift = (Dc.X(end,:) - Dc.X(1,:)) ./ (max(Dc.X) - min(Dc.X));
end
