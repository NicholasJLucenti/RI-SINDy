%% Six-state pooled-repression network at 6 and 2.5 samples per period
% dM_g/dt = -a_g*M_g + b_g/(1 + ((P_1 + P_2 + P_3)(t - tau)/K0)^n),   dP_g/dt = c_g*M_g - d_g*P_g,   g = 1, 2, 3
% Library [x, x^2, H] per gene with one shared Hill column; the same bounds and (K0, n, tau) for every method.
% 60 h burn-in dropped, whole periods in 13.5 h, noisy samples. The window starts at phase 0; at
% 2.5 samples per period the Hill-coefficient result reverses with phase (see higher_dim_figure.m).

clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(thisDir, '..', '..', 'src')));
addpath(fullfile(thisDir, '..', '..', 'paper', 'shared'));

%% Settings
seed     = 31;                          % per-realization Threefry substreams
n_rep    = 20;
noise_l  = [0 0.02 0.05];               % x SD of each clean series
f_l      = [1.0 0.9];                   % decay bound = f x true rate
spp_l    = [6 2.5];                     % samples per limit-cycle period
lambda   = 0.05;
K_check  = 100;
ri_opts  = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
a = [1.8 1.2 2.4];  b = [20 10 24];  c = [4 3 3.5];  d = [1.8 1.2 2.0];  K0 = 8;  n = 4;  tau = 0.7;
T_burn = 60;  T_obs = 13.5;
labels = {'RI-SINDy', 'LS-Hill', 'bounded', 'Ensemble', 'Traditional'};

%% Run
gene = kron(1:3, [1 1]);
builder = @(f) local_system(a, b, c, d, K0, n, f, gene);
[frhs, ~, ~, ~, ~, ~, x0] = builder(1);
[~, ~, ~, ~, per] = nd_make_data(frhs, x0, tau, T_burn, T_obs, 0.5, 0.05, 0);
fprintf('Pooled repression, 3 genes (6 states), period %.3f h, tau = %.1f, K0 = %g, n = %d\n', per, tau, K0, n);
cellid = 0;
for f = f_l
    for spp = spp_l
        for nz = noise_l
            cellid = cellid + 1;  R = nan(n_rep, 5, 16);  kap = nan(n_rep, 1);
            parfor r = 1:n_rep
                rs = RandStream('Threefry', 'Seed', seed);  rs.Substream = 1000*cellid + r;  RandStream.setGlobalStream(rs);
                [frhs, thfun, Xi_true, lb, ub, reg_col, x0] = builder(f);
                [R(r,:,:), info] = nd_run_one(frhs, thfun, Xi_true, lb, ub, reg_col, x0, tau, T_burn, T_obs, per/spp, nz, lambda, ri_opts, K_check, true(1,5));
                kap(r) = info(4);
            end
            fprintf('\n--- %.1f samples/period, noise %2.0f%%, f = %.1f (max kappa %.3f) ---\n', spp, 100*nz, f, median(kap, 'omitnan'));
            nd_table(R, labels);
        end
    end
end

function [frhs, thfun, Xi_true, lb, ub, reg_col, x0] = local_system(a, b, c, d, K0, n, f, gene)
    [frhs, thfun, Xi_true, lb, ub, reg_col, x0] = sys_pool(a, b, c, d, K0, n, f);
    [lb, ub] = nd_localize(lb, ub, gene, 2);
end

%% Local functions
function R = nd_fit_all(Theta, dXdt, lb, ub, reg_col, lambda, ri_opts, K_check, use)
% N-state fit_all_methods: 1 RI-SINDy, 2 LS-Hill, 3 bounded SINDy, 4 Ensemble-SINDy, 5 Traditional SINDy
    [~, p] = size(Theta);  nv = size(dXdt, 2);
    pinned = unique(reg_col(reg_col > 0));  free = setdiff(1:p, pinned);
    nm = 5;  R.Xi = repmat({zeros(p, nv)}, 1, nm);  R.ok = false(1, nm);  R.secs = zeros(1, nm);
    for m = find(use)
        tic;
        switch m
            case {1, 2}
                modes = {'drift', 'ls'};
                lbf = cellfun(@(x) x(free), lb, 'UniformOutput', false);
                ubf = cellfun(@(x) x(free), ub, 'UniformOutput', false);
                [Xi, ~, R.ok(m)] = nd_fit_risindy(Theta, dXdt, lbf, ubf, reg_col, modes{m}, ri_opts, K_check);
            case 3
                Xi = zeros(p, nv);
                for v = 1:nv, Xi(:,v) = nd_stlsq(Theta, dXdt(:,v), lb{v}, ub{v}, lambda, nonzeros(reg_col(v))); end
                R.ok(m) = true;
            case 4
                N = size(Theta, 1);  nb = 100;  B = zeros(p, nv, nb);
                for b = 1:nb
                    idx = randi(N, N, 1);
                    for v = 1:nv, B(:,v,b) = nd_stlsq(Theta(idx,:), dXdt(idx,v), lb{v}, ub{v}, lambda, nonzeros(reg_col(v))); end
                end
                Xi = zeros(p, nv);
                for v = 1:nv
                    for j = 1:p
                        kept = squeeze(B(j,v,:));  kept = kept(kept ~= 0);
                        if numel(kept) >= 0.5*nb, Xi(j,v) = median(kept); end
                    end
                end
                R.ok(m) = true;
            case 5
                Xi = zeros(p, nv);
                for v = 1:nv, Xi(:,v) = nd_stlsq(Theta, dXdt(:,v), -inf(1,p), inf(1,p), lambda, []); end
                R.ok(m) = true;
        end
        Xi(abs(Xi) < lambda) = 0;
        R.Xi{m} = Xi;  R.secs(m) = toc;
    end
end

function [Xi, Xi_var, ok] = nd_fit_risindy(Theta, dXdt, lb, ub, reg_col, mode, opts, K_check)
    pinned = unique(reg_col(reg_col > 0));
    free   = setdiff(1:size(Theta, 2), pinned);
    cs = vecnorm(Theta(:, free), 2, 1);  ts = vecnorm(dXdt, 2, 1);
    lbN = cell(1, numel(lb));  ubN = lbN;
    for v = 1:numel(lb), lbN{v} = lb{v} .* cs / ts(v);  ubN{v} = ub{v} .* cs / ts(v); end
    f = @(XiN, XiN_var, vi, col_scale, target_scale) ...
        reg_coef(XiN, XiN_var, vi, col_scale, target_scale, Theta, dXdt, reg_col, pinned, free, mode);
    [Xi, Xi_var] = risindy(Theta, dXdt, f, pinned, lbN, ubN, opts);
    ok = all(isfinite(Xi(:)));
    if K_check > 0 && ok
        o = opts;  o.n_iter = K_check;
        Xi2 = risindy(Theta, dXdt, f, pinned, lbN, ubN, o);
        ok = all(abs(Xi2(pinned,:) - Xi(pinned,:)) <= 0.01*abs(Xi(pinned,:)) + 1e-6, 'all');
    end
end

function xi = nd_stlsq(Theta, dxdt, lb, ub, lambda, keep)
% bounded STLSQ; columns with lb = ub = 0 are not in this equation
    o = optimoptions('lsqlin', 'Display', 'none');
    active = ~(lb(:) == 0 & ub(:) == 0);
    for k = 1:15
        xi = zeros(size(Theta, 2), 1);
        xi(active) = lsqlin(Theta(:, active), dxdt, [], [], [], [], lb(active), ub(active), [], o);
        new_active = abs(xi) >= lambda & active;
        new_active(keep) = true;
        if isequal(new_active, active), break; end
        active = new_active;
    end
    xi(~active) = 0;
end

function [tg, X, dXdt, Xc, per, osc] = nd_make_data(frhs, x0, tau, T_burn, T_obs, dt_sample, dt, noise, h)
% synthetic window as make_twin: burn-in dropped, whole periods in T_obs, noisy samples
    if nargin < 9, h = 0.0025; end
    Tf = T_burn + T_obs + 40;  N = round(Tf/h) + 1;  L = round(tau/h);  nv = numel(x0);
    t = (0:N-1)'*h - T_burn;  Z = zeros(N, nv);  Z(1,:) = x0;
    for k = 2:N
        if k-1-L >= 1, zd = Z(k-1-L,:); else, zd = x0; end
        Z(k,:) = Z(k-1,:) + h*frhs(Z(k-1,:), zd);
    end
    w = t >= 0;  tw = t(w);  Zw = Z(w,:);
    u = Zw(:,1) - mean(Zw(:,1));  up = tw(find(u(1:end-1) < 0 & u(2:end) >= 0));
    late = Zw(tw > T_obs, :);  early = Zw(tw <= T_obs, :);
    osc = numel(up) >= 3 && all(std(late, 0, 1) > 0.5*std(early, 0, 1)) && all(std(early, 0, 1) > 1e-3*max(abs(mean(early, 1)), 1e-6));
    per = NaN;  if numel(up) >= 2, per = mean(diff(up)); end
    tg = []; X = []; dXdt = []; Xc = [];
    if ~osc || floor(T_obs/per) < 1, osc = false; return; end
    T  = round(floor(T_obs/per)*per/dt)*dt;
    ts = linspace(0, T, round(T/dt_sample) + 1)';  tg = (0:dt:T)';
    Zs = interp1(t, Z, ts);
    X  = interp1(ts, Zs + noise*std(Zs, 0, 1).*randn(size(Zs)), tg, 'spline');
    Xc = interp1(t, Z, tg);
    dXdt = zeros(size(X));
    for j = 1:nv, dXdt(:,j) = smooth_derivative(X(:,j), dt, 3, 11); end
end

function Z = nd_simulate(Xi, thfun, tg, Xdata, tau, dt, T)
% N-state simulate
    N = round(T/dt) + 1;  L = round(tau/dt);  nv = size(Xdata, 2);
    cap = 1e3*max(abs(Xdata(:)));
    Z = nan(N, nv);  Z(1,:) = Xdata(1,:);
    for k = 2:N
        if k-1-L >= 1, zd = Z(k-1-L,:); else, zd = interp1(tg, Xdata, max((k-2)*dt - tau, 0)); end
        Z(k,:) = Z(k-1,:) + dt * (thfun(Z(k-1,:), zd) * Xi);
        if any(~isfinite(Z(k,:))) || any(abs(Z(k,:)) > cap), Z(k:end,:) = NaN;  break; end
    end
end

function s = nd_score(Xi, Xi_true, reg_col, Zsim, Xc, per_true, dt, osc_frac)
% structure, coefficient and free-run scores of one model
    rv = find(reg_col > 0);  uv = find(reg_col == 0);
    S = Xi ~= 0;  St = Xi_true ~= 0;
    s.exact     = isequal(S, St);
    s.exact_reg = isequal(S(:,rv), St(:,rv));
    s.exact_unr = isequal(S(:,uv), St(:,uv));
    s.spur = nnz(S & ~St);  s.miss = nnz(~S & St);
    fe = @(c) 100*norm(Xi(:,c) - Xi_true(:,c), 'fro') / norm(Xi_true(:,c), 'fro');
    s.cerr = fe(1:size(Xi,2));  s.cerr_reg = fe(rv);  s.cerr_unr = NaN;  if ~isempty(uv), s.cerr_unr = fe(uv); end
    he = zeros(1, numel(rv));
    for q = 1:numel(rv), v = rv(q);  he(q) = 100*(Xi(reg_col(v),v) - Xi_true(reg_col(v),v)) / Xi_true(reg_col(v),v); end
    s.herr = mean(abs(he));  s.herr_signed = mean(he);
    W = Zsim(1:size(Xc,1), :);
    s.rel = norm(W - Xc, 'fro') / norm(Xc, 'fro');
    if any(~isfinite(W(:))), s.rel = NaN; end
    s.rmse = mean(sqrt(mean((W - Xc).^2, 1)));
    late = Zsim(round(end/2):end, :);
    s.sust = all(isfinite(late(:))) && all(std(late, 0, 1) > osc_frac * std(Xc, 0, 1));
    s.amp = NaN;  s.perr = NaN;
    if s.sust
        s.amp = mean(std(late, 0, 1) ./ std(Xc, 0, 1));
        u = late(:,1) - mean(late(:,1));  tt = (0:numel(u)-1)'*dt;
        up = tt(find(u(1:end-1) < 0 & u(2:end) >= 0));
        if numel(up) >= 3, s.perr = 100*(mean(diff(up)) - per_true) / per_true; end
    end
end

function [res, info] = nd_run_one(frhs, thfun, Xi_true, lb, ub, reg_col, x0, tau, T_burn, T_obs, dt_sample, noise, lambda, ri_opts, K_check, use)
% one realization: fit the five methods and score them
    dt = 0.05;  T_sim = 120;  osc_frac = 0.2;
    nf = 16;  res = nan(5, nf);
    [tg, X, dXdt, Xc, per, osc] = nd_make_data(frhs, x0, tau, T_burn, T_obs, dt_sample, dt, noise);
    info = [per, NaN, NaN, NaN, NaN];
    if ~osc, return; end
    Theta = thfun(X, get_delayed(tg, X, tau));
    rv = find(reg_col > 0);  kap = zeros(1, numel(rv));
    for q = 1:numel(rv)
        Mq = X(:,rv(q));  Hq = Theta(:, reg_col(rv(q)));
        kap(q) = mean(Mq)*mean(Mq.*Hq) / (mean(Hq)*mean(Mq.^2));
    end
    info = [per, round(tg(end)/per), round(tg(end)/dt_sample) + 1, max(kap), min(kap)];
    R = nd_fit_all(Theta, dXdt, lb, ub, reg_col, lambda, ri_opts, K_check, use);
    for m = find(use)
        if ~R.ok(m), res(m,1) = 0; continue; end
        Z = nd_simulate(R.Xi{m}, thfun, tg, X, tau, dt, T_sim);
        s = nd_score(R.Xi{m}, Xi_true, reg_col, Z, Xc, per, dt, osc_frac);
        res(m,:) = [1 s.exact s.exact_reg s.exact_unr s.spur s.miss s.cerr s.cerr_reg s.cerr_unr ...
                    s.herr s.herr_signed s.rel s.rmse s.sust s.perr s.amp];
    end
end

function nd_table(r, labels)
% per-method table for one cell; rates over all fits, errors over converged fits
    fprintf('   %-12s %5s %6s %6s %5s %13s %13s %13s %13s %5s %8s %6s %6s %6s\n', 'method', 'conv', 'exAll', 'exReg', 'spur', ...
            'coefErr %', 'coefErrReg %', '|HillErr| %', 'HillErr sgn %', 'osc', 'perErr%', 'amp', 'relL2', 'RMSE');
    for m = 1:numel(labels)
        v = squeeze(r(:, m, :));  if isvector(v), v = v(:)'; end
        v = v(~isnan(v(:,1)), :);  if isempty(v), continue; end
        ok = v(:,1) == 1;  c = v(ok,:);  rate = @(k) 100*mean(ok & v(:,k) == 1);
        ms = @(k) sprintf('%5.1f+/-%5.1f', mean(c(:,k), 'omitnan'), std(c(:,k), 'omitnan'));
        fprintf('   %-12s %4.0f%% %5.0f%% %5.0f%% %5.2f %13s %13s %13s %13s %4.0f%% %+8.1f %6.2f %6.2f %6.3f\n', labels{m}, 100*mean(ok), ...
                rate(2), rate(3), mean(c(:,5)), ms(7), ms(8), ms(10), ms(11), rate(14), mean(c(:,15), 'omitnan'), ...
                mean(c(:,16), 'omitnan'), median(c(:,12), 'omitnan'), median(c(:,13), 'omitnan'));
    end
end

function [lb, ub] = nd_localize(lb, ub, gene, n_poly_blocks)
% gene-local library: polynomial columns of other genes are fixed to 0
    nv = numel(gene);
    for v = 1:nv
        for b = 1:n_poly_blocks
            cols = (b - 1)*nv + find(gene ~= gene(v));
            lb{v}(cols) = 0;  ub{v}(cols) = 0;
        end
    end
end

function [frhs, thfun, Xi_true, lb, ub, reg_col, x0] = sys_pool(a, b, c, d, K0, n, f)
% the pooled-repression network with G genes
    G = numel(a);  nv = 2*G;  ip = 2:2:nv;  im = 1:2:nv;
    hill = @(z) 1 ./ (1 + (max(z, 0)/K0).^n);
    frhs = @(x, xd) reshape([-a.*x(im) + b*hill(sum(xd(ip))); c.*x(im) - d.*x(ip)], 1, []);
    thfun = @(x, xd) [x, x.^2, hill(sum(xd(:, ip), 2))];
    p = 2*nv + 1;  reg_col = zeros(1, nv);  reg_col(im) = p;
    Xi_true = zeros(p, nv);  rates = zeros(1, nv);
    for g = 1:G
        Xi_true([im(g) p], im(g)) = [-a(g); b(g)];  Xi_true([im(g) ip(g)], ip(g)) = [c(g); -d(g)];
        rates([im(g) ip(g)]) = [a(g) d(g)];
    end
    lb = cell(1, nv);  ub = lb;
    for v = 1:nv
        own = [v, nv + v];  oth = setdiff(1:2*nv, own);  l = zeros(1, p);  u = zeros(1, p);
        if reg_col(v) > 0, l(1:2*nv) = -inf;  u(p) = inf; else, l(own) = -inf;  u(oth) = inf; end
        u(v) = -f*rates(v);  lb{v} = l;  ub{v} = u;
    end
    x0 = reshape([0.7 + 0.1*(1:G); 1.0 + 0.1*(1:G)], 1, []);
end
