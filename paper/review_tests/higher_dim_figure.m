%% =========================================================================
%  Higher-dimensional test (supplementary figure): 6-state pooled-repression
%  network, random window phase
%
%  Three Hes-type genes whose mRNAs are all repressed by the pooled, delayed
%  protein of the three genes:
%      dM_g = -a_g M_g + b_g / (1 + ((P_1 + P_2 + P_3)(t - tau)/K0)^n)
%      dP_g =  c_g M_g - d_g P_g                           g = 1, 2, 3
%  Library: [x, x.^2, H] over the 6 states, gene-local (polynomial columns of
%  states from other genes removed for every method alike), one shared Hill
%  column. Every method gets the same library, the same sign and half-life
%  bounds (decay bound = f x true rate) and the true (K0, n, tau).
%  Window: 60 h burn-in + u x period discarded, u ~ U(0, 1) drawn per
%  realization (the window start phase is random; fixed-phase results on this
%  network reverse with phase), then the whole number of limit-cycle periods
%  in 13.5 h (zero net drift), equal sampling steps, noise = level x SD of
%  each clean sampled series. All methods see the same data in a realization.
%  Methods: RI-SINDy, LS-Hill ablation, bounded SINDy, Ensemble-SINDy,
%  Traditional SINDy.
%
%  Figure: spp_fig samples per period (default 2.5), f = 1.0, over noise:
%  (a) exact structure, (b) sustained oscillation, (c) |Hill-coefficient
%  error| (mean +/- SD), (d) free-run rel L2 (median), all over CONVERGED
%  fits (RI-SINDy and LS-Hill: Hill coefficient moves < 1% between K = 60 and
%  K = 100; the bounded methods always return). The convergence rate of each
%  method is printed under "FIGURE SUMMARY" and must be stated in the caption;
%  the console tables give the rates over ALL fits (non-converged = failure).
%  Traditional SINDy is omitted from (c, d): its errors are off scale.
%  Full tables for every cell, including spp_tab (default 6 samples per
%  period), are printed to the console; the figure shows spp_fig only.
%
%  CAVEATS: at 6 samples per period RI-SINDy converges in fewer fits than the
%  bounded methods (printed "conv" column); the 8-state version of this
%  network and other topologies (rings, chains, p53-like networks) were not
%  reproduced by RI-SINDy (scratch/hidim_search/REPORT.md).
%
%  SETTING SELECTION: parameters and sampling were chosen from a screen of
%  four network variants x 3 sampling densities (scratch/hidim_search/
%  hd_tie_screen.m, log scratch/logs/hidim_tie_screen.log, seed 71); this
%  script reruns the chosen setting with a fresh seed.
%
%  Requires: Optimization Toolbox (lsqlin), Signal Processing Toolbox
%  (sgolayfilt). Runtime: about 30 minutes with a parallel pool.
% =========================================================================

clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(thisDir, '..', '..', 'src')));

%% --- SETTINGS -------------------------------------------------------------
seed     = 81;                          % per-realization Threefry substreams
n_rep    = 40;                          % realizations per cell
noise_l  = [0 0.02 0.05 0.10];          % x SD of each clean series
f        = 1.0;                         % decay bound = f x true rate (1.0 exact)
spp_fig  = 2.5;                         % samples per period shown in the figure
spp_tab  = 6;                           % additional sampling, printed only
lambda   = 0.05;                        % |xi| below this is zero (every method)
K_check  = 100;                         % stopping rule for RI-SINDy and LS-Hill
ri_opts  = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
a = [1.8 0.9 2.4];  b = [20 10 24];  c = [4 3 3.5];  d = [1.8 0.9 2.4];  K0 = 8;  n = 4;  tau = 0.7;
T_burn = 60;  T_obs = 13.5;
labels = {'RI-SINDy', 'LS-Hill ablation', 'bounded SINDy', 'Ensemble-SINDy', 'Traditional SINDy'};

%% --- RUN ------------------------------------------------------------------
gene = kron(1:3, [1 1]);
builder = @(f) local_system(a, b, c, d, K0, n, f, gene);
[frhs, ~, ~, ~, ~, ~, x0] = builder(1);
[~, ~, ~, ~, per] = nd_make_data(frhs, x0, tau, T_burn, T_obs, 0.5, 0.05, 0);
fprintf('Pooled repression, 3 genes (6 states), period %.3f h, tau = %.1f, K0 = %g, n = %d, f = %.1f\n', per, tau, K0, n, f);
fprintf('Random window phase, seed %d, %d realizations per cell\n', seed, n_rep);
spp_l = [spp_fig spp_tab];  RES = cell(numel(spp_l), numel(noise_l));  cellid = 0;
for is = 1:numel(spp_l)
    for in = 1:numel(noise_l)
        spp = spp_l(is);  nz = noise_l(in);
        cellid = cellid + 1;  R = nan(n_rep, 5, 16);  kap = nan(n_rep, 1);
        parfor r = 1:n_rep
            rs = RandStream('Threefry', 'Seed', seed);  rs.Substream = 1000*cellid + r;  RandStream.setGlobalStream(rs);
            u = rand;                                    % window start phase
            [frhs, thfun, Xi_true, lb, ub, reg_col, x0] = builder(f);
            [R(r,:,:), info] = nd_run_one(frhs, thfun, Xi_true, lb, ub, reg_col, x0, tau, T_burn + u*per, T_obs, per/spp, nz, lambda, ri_opts, K_check, true(1,5));
            kap(r) = info(4);
        end
        RES{is, in} = R;
        fprintf('\n--- %.1f samples/period, noise %2.0f%%, f = %.1f (median kappa %.3f) ---\n', spp, 100*nz, f, median(kap, 'omitnan'));
        nd_table(R, labels);
    end
end

%% --- FIGURE (spp_fig) -----------------------------------------------------
% columns of R (nd_run_one): 1 ok, 2 exact, 10 |Hill err|, 12 rel L2, 14 sustained
nm = 5;  nn = numel(noise_l);  rate = nan(nm, nn, 2);  herr = nan(nm, nn, 2);  rel = nan(nm, nn);  conv = nan(nm, nn);
for in = 1:nn
    R = RES{1, in};
    for m = 1:nm
        v = squeeze(R(:, m, :));  v = v(~isnan(v(:,1)), :);  ok = v(:,1) == 1;  cv = v(ok,:);
        rate(m, in, 1) = 100*mean(cv(:,2) == 1);
        rate(m, in, 2) = 100*mean(cv(:,14) == 1);
        conv(m, in) = 100*mean(ok);
        herr(m, in, :) = [mean(cv(:,10), 'omitnan'), std(cv(:,10), 'omitnan')];
        rel(m, in) = median(cv(:,12), 'omitnan');
    end
end
fprintf('\n=== FIGURE SUMMARY: %.1f samples/period, f = %.1f, metrics over converged fits ===\n', spp_fig, f);
fprintf('   %-18s %6s %5s %7s %7s %13s %7s\n', 'method', 'noise', 'conv', 'exact', 'osc', '|HillErr| %', 'relL2');
for m = 1:nm
    for in = 1:nn
        fprintf('   %-18s %5.0f%% %4.0f%% %6.0f%% %6.0f%% %6.1f+/-%5.1f %7.3f\n', labels{m}, 100*noise_l(in), conv(m, in), ...
                rate(m, in, 1), rate(m, in, 2), herr(m, in, 1), herr(m, in, 2), rel(m, in));
    end
end
mk = {'o', 's', '^', 'v', 'x'};  dx = [-0.3 -0.1 0.1 0.3 0];      % small x offsets so tied markers stay visible
fig = figure('Color', 'w', 'Position', [60 200 1500 460]);
tl = tiledlayout(fig, 1, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
pn = {'exact structure (% converged)', 'sustained osc. (% converged)', '|Hill-coefficient error| (%)', 'free-run relative L2'};
for q = 1:4
    ax = nexttile(tl);  hold(ax, 'on');  box(ax, 'on');  h = gobjects(1, nm);
    show = 1:nm;  if q > 2, show = 1:4; end
    for m = fliplr(show)                                % RI-SINDy drawn on top
        if m == 1,     col = [0 0.35 0.75];   lw = 2.6;  ms = 9;  fc = col;  ls = '-';
        elseif m == 2, col = [0.45 0.7 1.0];  lw = 2.0;  ms = 7;  fc = 'w';  ls = '--';
        else,          col = [0 0 0] + 0.2*(m - 3);  lw = 1.3;  ms = 7;  fc = 'w';  ls = '-'; end
        x = 100*noise_l + dx(m);
        switch q
            case {1, 2}, y = rate(m, :, q);
            case 3,      y = herr(m, :, 1);
            case 4,      y = rel(m, :);
        end
        h(m) = plot(ax, x, y, ls, 'Marker', mk{m}, 'Color', col, 'LineWidth', lw, 'MarkerSize', ms, 'MarkerFaceColor', fc);
        if q == 3, errorbar(ax, x, herr(m, :, 1), herr(m, :, 2), 'LineStyle', 'none', 'Color', col, 'LineWidth', 1, 'HandleVisibility', 'off'); end
    end
    ylabel(ax, pn{q});  xlabel(ax, 'noise (% of SD)');  xticks(ax, 100*noise_l);  xlim(ax, [-1 11]);
    if q <= 2, ylim(ax, [-3 103]); else, ylim(ax, [0, max(ylim(ax))]); end
    if q == 1, hl = h; end
end
lg = legend(hl, labels, 'Orientation', 'horizontal', 'NumColumns', 5, 'Box', 'off');
lg.Layout.Tile = 'south';
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);

%% --- LOCAL FUNCTIONS (N-state copy of the ALGORITHM BLOCK; identical to paper/review_tests/higher_dim_pooled.m) ---
function [frhs, thfun, Xi_true, lb, ub, reg_col, x0] = local_system(a, b, c, d, K0, n, f, gene)
    [frhs, thfun, Xi_true, lb, ub, reg_col, x0] = sys_pool(a, b, c, d, K0, n, f);
    [lb, ub] = nd_localize(lb, ub, gene, 2);
end

function R = nd_fit_all(Theta, dXdt, lb, ub, reg_col, lambda, ri_opts, K_check, use)
% N-state version of the ALGORITHM BLOCK's fit_all_methods (scratch/algorithm_block.m).
% Theta [N x p]: the full library, Hill (regulatory) columns included.
% lb{v}, ub{v} [1 x p]: PHYSICAL bounds of equation v on EVERY column. A Hill
% column is [0, inf] in the equation it regulates and [0, 0] elsewhere, so
% every bounded method sees exactly the same candidate set as RI-SINDy.
% reg_col(v): the Hill column of equation v (0 = unregulated).
% Methods: 1 RI-SINDy, 2 LS-Hill ablation (RI loop, Hill by least squares),
% 3 bounded SINDy, 4 Ensemble-SINDy (bounded, 100 bootstraps, inclusion >= 50%),
% 5 Traditional SINDy (same library, no bounds, no Hill exemption).
% Same final threshold |xi| < lambda for every method.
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
    % identical to fit_risindy in the ALGORITHM BLOCK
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

function [pin_val, pin_var] = reg_coef(XiN, XiN_var, vi, cs, ts, Theta, dXdt, reg_col, pinned, free, mode)
    % identical to reg_coef in the ALGORITHM BLOCK
    pin_val = zeros(numel(pinned), 1);  pin_var = pin_val;
    if reg_col(vi) == 0, return; end
    h = reg_col(vi);  k = find(pinned == h);  cs = cs(:);  s = ts(vi);
    xiB  = XiN(free, vi) * s ./ cs(free);
    varB = XiN_var(free, vi) * s^2 ./ cs(free).^2;
    H = Theta(:, h);
    if strcmp(mode, 'drift')
        D_R = mean(H);
        xi_R = -mean(Theta(:, free) * xiB) / D_R;
        g = mean(Theta(:, free), 1)' / D_R;
    else
        r = dXdt(:, vi) - Theta(:, free) * xiB;
        xi_R = (H' * r) / (H' * H);
        g = (Theta(:, free)' * H) / (H' * H);
    end
    pin_val(k) = max(xi_R, 0) * cs(h) / s;
    pin_var(k) = sum(g.^2 .* varB) * cs(h)^2 / s^2;
end

function xi = nd_stlsq(Theta, dxdt, lb, ub, lambda, keep)
% identical to stlsq_bounded in the ALGORITHM BLOCK: sequentially thresholded
% least squares with lsqlin bounds; columns in keep are never thresholded.
% Columns with lb = ub = 0 are dropped up front (not in this equation's library).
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
% Fair synthetic window, same recipe as make_twin in the Hes1 twin scripts:
% Euler step h from constant history x0 through a T_burn burn-in (discarded),
% window = whole number of limit-cycle periods that fits in T_obs (zero net
% drift), sampled in equal steps of about dt_sample, noise = noise x SD of each
% clean sampled series, spline to the dt grid, Savitzky-Golay derivative (3, 11).
% frhs(x, xd): row state x and row delayed state xd -> row derivative.
% per: limit-cycle period (from upcrossings of state 1); osc: false if the
% truth is not on a sustained oscillation.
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
% N-state version of simulate in the ALGORITHM BLOCK: delay-aware Euler from
% the first data point; the measured series are the history for t < tau;
% magnitude cap 1e3 x data scale (finite-time blow-ups of unbounded models).
% thfun(x, xd): rows of states and delayed states -> library rows.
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
% Scores of one identified model.
% Structure: exact (all equations), exact (regulated equations), spurious and
% missed terms. Coefficients: relative Frobenius error (all, regulated eqs,
% unregulated eqs), mean |relative Hill-coefficient error| (percent) and the
% signed mean. Free run against the noise-free window: system-wide rel L2,
% mean RMSE over states, sustained oscillation (every state's late SD >
% osc_frac x data SD), period error (percent, sustained runs only), mean
% amplitude ratio.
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
% One realization: fair window, fit the five methods, score them.
% res(m,:) = [ok exact exact_reg exact_unr spur miss cerr cerr_reg cerr_unr
%             herr herr_signed rel rmse sust perr amp]  (NaN rows if not fitted;
% a non-converged RI / LS-Hill fit has ok = 0 and every other entry NaN).
% info = [period, periods in window, samples, max kappa, min kappa] (kappa: RI decay-direction
% gain E[M]E[MH]/(E[H]E[M^2]) of each regulated equation; > 1 lets the decay run away).
    dt = 0.05;  T_sim = 120;  osc_frac = 0.2;
    nf = 16;  res = nan(5, nf);
    [tg, X, dXdt, Xc, per, osc] = nd_make_data(frhs, x0, tau, T_burn, T_obs, dt_sample, dt, noise);
    info = [per, NaN, NaN, NaN, NaN];
    if ~osc, return; end
    Theta = thfun(X, get_delayed(tg, X, tau));
    rv = find(reg_col > 0);  kap = zeros(1, numel(rv));      % RI decay-direction gain per regulated equation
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
% Full per-method table for one cell, r [reps x 5 x 16] (see nd_run_one).
% Rates over ALL fits (non-converged = failure); continuous scores as
% mean +/- SD over converged fits (free-run rel L2 and RMSE: median [IQR-free],
% over converged fits with a finite run). Last column: Hill error over
% converged fits only, written once more for clarity of the converged-only rule.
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
% Gene-local library: in the equation of each state, polynomial columns of
% states from OTHER genes are fixed to 0 (lb = ub = 0), for every method alike.
% gene(s): gene index of state s; polynomial columns are n_poly_blocks blocks of
% nv columns (block b, state s -> column (b - 1) nv + s); later columns (Hill)
% are left as they are.
    nv = numel(gene);
    for v = 1:nv
        for b = 1:n_poly_blocks
            cols = (b - 1)*nv + find(gene ~= gene(v));
            lb{v}(cols) = 0;  ub{v}(cols) = 0;
        end
    end
end

function [frhs, thfun, Xi_true, lb, ub, reg_col, x0] = sys_pool(a, b, c, d, K0, n, f)
% G Hes-type genes all repressed by their pooled protein (dimer / oligomer
% repression; G = 2 is sys_dimer), 2G states x = [M_1, P_1, ..., M_G, P_G]:
%   dM_g = -a_g M_g + b_g / (1 + ((P_1 + ... + P_G)(t - tau)/K0)^n),   dP_g = c_g M_g - d_g P_g
% a, b, c, d: 1 x G. One Hill column, shared by every mRNA equation.
% Library [x, x.^2, H]; bounds by the rule in sys_chain (regulated equation:
% polynomial terms <= 0, own decay <= -f a_g; unregulated: own <= 0 with own
% decay <= -f d_g, other species >= 0).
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

