%% =========================================================================
%  Figure 2: conditioning and coefficient accuracy with and without the Hill
%  column (R2-4, R1-m5)
%
%  Synthetic Hes1 truth of hes1_twin_benchmark.m with n = 6 (a = d = 1.8,
%  b = 20, c = 4, K0 = 2.7, tau = 0.3 h; limit cycle, period 2 h). The model
%  is run through a 40 h burn-in; the window is 3 whole periods (zero net
%  drift, no start-up transient), sampled 3 times per period (every 0.67 h,
%  close to experimental time-lapse sampling), with measurement noise
%  0-20% of each series' SD. Library [1, M, M^2, P, P^2] + Hill, the bounds
%  of hes1_twin_benchmark.m, decay prior exact (f = 1.0) or 10% loose (0.9).
%  Reported (mean +/- SD over n_rep realizations): absolute condition
%  numbers of the unit-norm library with and without the Hill column, their
%  ratio and the Hill variance inflation factor; coefficient and Hill
%  errors and exact structure of RI-SINDy, the LS-Hill ablation and bounded
%  SINDy (the ablation scores as bounded SINDy, so the gain is the drift
%  balance's).
%  Figure: (a) condition number, H regressed vs H removed; (b) coefficient
%  error vs noise, RI-SINDy and bounded SINDy, exact and loose half-life.
%  Realizations run in parallel, each on its own substream of a seeded
%  generator. Requires Optimization, Signal Processing and Parallel
%  Computing Toolboxes. Runtime: about 3 minutes on 16 cores.
% =========================================================================
clear; clc;
addpath(genpath(fullfile(fileparts(mfilename('fullpath')), '..', 'src')));
dt = 0.02;  lambda = 0.05;
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
sr3 = struct('start', [1.5 4], 'p_lb', [0.5 1], 'p_ub', [10 20]);
a = 1.8;  d = 1.8;  K0 = 2.7;
n = 6;  tau = 0.3;  b = 20;  c = 4;      % Fig 5 truth
pM = [0 0; 1 0; 2 0; 0 1; 0 2];  p = 6;   % paper library [1, M, M^2, P, P^2] + Hill
n_rep = 20;  ncyc = 3;  sp = 3;  nz_l = [0 0.02 0.05 0.10 0.20];  f_l = [1.0 0.9];
[tg, ~, ~, Xc, per] = twin_sp(a, b, c, d, K0, n, tau, ncyc, 8, dt, 0);
Th = lib_eval(pM, Xc(:,1), Xc(:,2), get_delayed(tg, Xc(:,2), tau), K0, n);  B = Th(:,1:p-1);  H = Th(:,p);
kB = cond(B./vecnorm(B));  kBH = cond(Th./vecnorm(Th));  r = H - B*(B\H);  vif = sum((H-mean(H)).^2)/sum(r.^2);
fprintf('period %.2f h, sampled every %.2f h; kappa %.0f (H regressed) -> %.0f (H removed), %.2fx, Hill VIF %.0f\n', per, per/sp, kBH, kB, kBH/kB, vif);
[I2, I3, I4] = ndgrid(1:numel(nz_l), 1:2, 1:n_rep);  J = [I2(:) I3(:) I4(:)];
nJ = size(J,1);  out = nan(nJ, 9);
parfor j = 1:nJ
    rs = RandStream('Threefry', 'Seed', 2026);  rs.Substream = j;  RandStream.setGlobalStream(rs);
    nz = nz_l(J(j,1));  f = f_l(J(j,2));
    lf = @(m, q, dd, k0, nn) lib_eval(pM, m, q, dd, k0, nn);
    lb = {[0, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf]};  ub = {[0, -f*a, 0, 0, 0], [0, inf, inf, -f*d, 0]};
    Xi_true = zeros(6,2);  Xi_true([2 6],1) = [-a; b];  Xi_true([2 4],2) = [c; -d];
    [tg, X, dXdt] = twin_sp(a, b, c, d, K0, n, tau, ncyc, sp, dt, nz);
    R = fit_all_methods(tg, X, dXdt, lf, 2, tau, K0, n, lb, ub, [6 0], lambda, ri_opts, 100, sr3, logical([1 1 1 0 0 0 0 0 0]));
    e = nan(1, 9);
    for q = 1:3
        if ~R.ok(q), continue; end
        Xi = R.Xi{q};  e(3*q-2:3*q) = [100*norm(Xi - Xi_true,'fro')/norm(Xi_true,'fro'), 100*(Xi(6,1)-b)/b, isequal(Xi~=0, Xi_true~=0)];
    end
    out(j,:) = e;
end
Em = nan(numel(nz_l), 2, 3);  Es = Em;
fprintf('%4s %3s | %-22s %-22s %-22s | %s\n', 'nz', 'f', 'RI cerr (herr)', 'LS-Hill cerr (herr)', 'bounded cerr (herr)', 'exact RI/LS/bnd');
for i3 = 1:2, for i2 = 1:numel(nz_l)
    k = J(:,1)==i2 & J(:,2)==i3;  v = out(k,:);  mv = mean(v, 1, 'omitnan');  sv = std(v, 0, 1, 'omitnan');
    for q = 1:3, Em(i2,i3,q) = mv(3*q-2);  Es(i2,i3,q) = sv(3*q-2); end
    fprintf('%3.0f%% %3.1f | %5.1f+/-%4.1f (%+5.1f) %5.1f+/-%4.1f (%+5.1f) %5.1f+/-%4.1f (%+5.1f) | %3.0f%%/%3.0f%%/%3.0f%%\n', 100*nz_l(i2), f_l(i3), ...
        mv(1), sv(1), mv(2), mv(4), sv(4), mv(5), mv(7), sv(7), mv(8), 100*mv(3), 100*mv(6), 100*mv(9));
end, end

%% --- FIGURE ----------------------------------------------------------------
fig = figure('Color', 'w', 'Position', [80 200 1200 520]);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
co = lines(2);
ax = nexttile(tl);  hold(ax, 'on');  box(ax, 'on');
bh = bar(ax, [1 2], [kBH kB], 0.6, 'FaceColor', 'flat');  bh.CData = [co(2,:); co(1,:)];
text(ax, 2, 0.75*kBH, [sprintf('%.1f', kBH/kB) '\times lower'], 'HorizontalAlignment', 'center');
text(ax, [1 2], [kBH kB] + 0.03*kBH, {sprintf('%.0f', kBH), sprintf('%.0f', kB)}, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom');
set(ax, 'XTick', [1 2], 'XTickLabel', {'H regressed', 'H removed'});  xlim(ax, [0.4 2.6]);  ylim(ax, [0 1.2*kBH]);
ylabel(ax, 'condition number \kappa');
ax = nexttile(tl);  hold(ax, 'on');  box(ax, 'on');
lsty = {'-', '--'};  h = gobjects(1, 4);  xo = [-0.25 0.25];
for i3 = 1:2
    for q = [3 1]
        k = (q == 3) + 1;  col = co(k,:);
        h(2*(i3-1) + k) = errorbar(ax, 100*nz_l + xo(k), Em(:,i3,q), Es(:,i3,q), lsty{i3}, 'Marker', 'o', 'Color', col, ...
            'LineWidth', 1.8, 'MarkerSize', 8, 'MarkerFaceColor', col*(i3 == 1) + (i3 == 2));
    end
end
set(ax, 'XTick', 100*nz_l);  xlim(ax, [-1 21]);  ylim(ax, [0 45]);
xlabel(ax, 'noise (%)');  ylabel(ax, 'coefficient error (%)');
lg = legend(h, {'RI-SINDy, exact t_{1/2}', 'bounded SINDy, exact t_{1/2}', 'RI-SINDy, t_{1/2} 10% loose', 'bounded SINDy, t_{1/2} 10% loose'}, 'Orientation', 'horizontal', 'NumColumns', 2, 'Box', 'off');
lg.Layout.Tile = 'south';
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);

function Th = lib_eval(pM, m, q, dd, k0, nn)
    Th = [cell2mat(arrayfun(@(k) m.^pM(k,1) .* q.^pM(k,2), 1:size(pM,1), 'UniformOutput', false)), 1 ./ (1 + (max(dd, 0)/k0).^nn)];
end

function [tg, X, dXdt, Xc, per] = twin_sp(a, b, c, d, K0, n, tau, ncyc, sp, dt, noise)
    % Simulated from (M, P) = (0.7, 1.0) through a T_burn h burn-in that is discarded, so the
    % window lies on the limit cycle. The window is the whole number of periods that fits in
    % T h (zero net drift from start to end, the setting the drift balance assumes); it is
    % sampled at about dt_sample h (exactly n_s equal steps across the window).
    T_burn = 40;  h = 0.0025;  Tf = T_burn + 30;  N = round(Tf/h) + 1;  t = (0:N-1)'*h - T_burn;  L = round(tau/h);
    M = zeros(N,1);  P = zeros(N,1);  M(1) = 0.7;  P(1) = 1.0;
    for k = 2:N
        if k-1-L >= 1, Pd = P(k-1-L); else, Pd = P(1); end
        M(k) = M(k-1) + h*(-a*M(k-1) + b/(1 + (Pd/K0)^n));
        P(k) = P(k-1) + h*( c*M(k-1) - d*P(k-1));
    end
    w = t >= 0;  u = M(w) - mean(M(w));  tw = t(w);  up = tw(find(u(1:end-1) < 0 & u(2:end) >= 0));
    per = mean(diff(up));                                       % limit-cycle period
    T = round(ncyc*per/dt)*dt;  dt_sample = per/sp;            % ncyc whole periods, sp samples per period
    ts = linspace(0, T, round(T/dt_sample) + 1)';  tg = (0:dt:T)';
    Ms = interp1(t, M, ts);  Ps = interp1(t, P, ts);
    X  = [interp1(ts, Ms + noise*std(Ms)*randn(size(Ms)), tg, 'spline'), ...
          interp1(ts, Ps + noise*std(Ps)*randn(size(Ps)), tg, 'spline')];
    Xc = [interp1(t, M, tg), interp1(t, P, tg)];
    dXdt = [smooth_derivative(X(:,1), dt, 3, 11), smooth_derivative(X(:,2), dt, 3, 11)];
end

%% =========================================================================
%  ALGORITHM BLOCK (identical in every Hes1 and p53 script)
%% =========================================================================
function R = fit_all_methods(t, X, dXdt, libfun_kn, dvar, tau, k0, n, lb, ub, reg_col, lambda, ri_opts, K_check, sr3, use)
    % Fits the nine methods listed in the comparison scripts. lb{v}, ub{v}:
    % physical bounds on every column except the Hill column, which is the
    % last column and active in the equation with reg_col > 0.
    Theta = libfun_kn(X(:,1), X(:,2), get_delayed(t, X(:,dvar), tau), k0, n);
    p = size(Theta, 2);  nv = size(dXdt, 2);  h = p;  rv = find(reg_col > 0);
    lbH = lb;  ubH = ub;
    for v = 1:nv
        if reg_col(v) > 0, lbH{v} = [lb{v}, 0];  ubH{v} = [ub{v}, inf];
        else,              lbH{v} = [lb{v}, 0];  ubH{v} = [ub{v}, 0];   end
    end
    nm = 9;  R.Xi = repmat({zeros(p, nv)}, 1, nm);  R.ok = false(1, nm);  R.secs = zeros(1, nm);
    R.k0 = k0*ones(1, nm);  R.n = n*ones(1, nm);  R.off = zeros(nm, 2);
    keepv = @(v) h*(v == rv);
    for m = find(use)
        tic;
        switch m
            case {1, 2}                                   % RI-SINDy / LS-Hill ablation
                modes = {'drift', 'ls'};
                [Xi, ~, R.ok(m)] = fit_risindy(Theta, dXdt, lb, ub, reg_col, modes{m}, ri_opts, K_check);
            case 3                                        % bounded SINDy
                Xi = zeros(p, nv);
                for v = 1:nv, Xi(:,v) = stlsq_bounded(Theta, dXdt(:,v), lbH{v}, ubH{v}, lambda, nonzeros(keepv(v))); end
                R.ok(m) = true;
            case 4                                        % Hill removed from the library
                Xi = zeros(p, nv);
                for v = 1:nv, Xi(1:p-1,v) = stlsq_bounded(Theta(:,1:p-1), dXdt(:,v), lb{v}, ub{v}, lambda, []); end
                R.ok(m) = true;
            case 5                                        % Ensemble-SINDy
                N = size(Theta, 1);  nb = 100;  B = zeros(p, nv, nb);
                for b = 1:nb
                    idx = randi(N, N, 1);
                    for v = 1:nv, B(:,v,b) = stlsq_bounded(Theta(idx,:), dXdt(idx,v), lbH{v}, ubH{v}, lambda, nonzeros(keepv(v))); end
                end
                Xi = zeros(p, nv);
                for v = 1:nv
                    for j = 1:p
                        kept = squeeze(B(j,v,:));  kept = kept(kept ~= 0);
                        if numel(kept) >= 0.5*nb, Xi(j,v) = median(kept); end
                    end
                end
                R.ok(m) = true;
            case 6                                        % Nullcline-SINDy
                sc = @(off) nullcline_score(off, t, X, dXdt, libfun_kn, dvar, tau, k0, n, lbH, ubH, lambda, keepv);
                off = fminsearch(sc, [0 0], optimset('Display', 'off', 'MaxIter', 80));
                [~, Xi] = sc(off);  R.off(m,:) = off;  R.ok(m) = true;
            case {7, 8}                                   % SR3, (K0, n) searched / fixed
                [Xi, R.k0(m), R.n(m)] = sr3_fit(t, X, dXdt, libfun_kn, dvar, tau, lbH, ubH, rv, lambda, ...
                                                 sr3, m == 8, k0, n);
                R.ok(m) = true;
            case 9                                        % Traditional SINDy, no bounds
                Xi = zeros(p, nv);
                for v = 1:nv, Xi(:,v) = stlsq_bounded(Theta, dXdt(:,v), -inf(1,p), inf(1,p), lambda, []); end
                R.ok(m) = true;
        end
        Xi(abs(Xi) < lambda) = 0;
        R.Xi{m} = Xi;  R.secs(m) = toc;
    end
end

function [Xi, Xi_var, ok] = fit_risindy(Theta, dXdt, lb, ub, reg_col, mode, opts, K_check)
    % RI-SINDy through src/risindy.m. reg_col(v) is the regulatory column of
    % equation v (0 = none); those columns are never regressed. lb{v}, ub{v}
    % are PHYSICAL bounds on the other columns and are converted here to the
    % normalized units risindy.m works in. mode 'drift' = drift balance
    % (RI-SINDy); 'ls' = least squares on the residual (ablation).
    pinned = unique(reg_col(reg_col > 0));
    free   = setdiff(1:size(Theta, 2), pinned);
    cs = vecnorm(Theta(:, free), 2, 1);  ts = vecnorm(dXdt, 2, 1);
    lbN = cell(1, numel(lb));  ubN = lbN;
    for v = 1:numel(lb), lbN{v} = lb{v} .* cs / ts(v);  ubN{v} = ub{v} .* cs / ts(v); end
    f = @(XiN, XiN_var, vi, col_scale, target_scale) ...
        reg_coef(XiN, XiN_var, vi, col_scale, target_scale, Theta, dXdt, reg_col, pinned, free, mode);
    [Xi, Xi_var] = risindy(Theta, dXdt, f, pinned, lbN, ubN, opts);
    ok = true;
    if K_check > 0
        o = opts;  o.n_iter = K_check;
        Xi2 = risindy(Theta, dXdt, f, pinned, lbN, ubN, o);
        ok = all(abs(Xi2(pinned,:) - Xi(pinned,:)) <= 0.01*abs(Xi(pinned,:)) + 1e-6, 'all');
    end
end

function [pin_val, pin_var] = reg_coef(XiN, XiN_var, vi, cs, ts, Theta, dXdt, reg_col, pinned, free, mode)
    % Regulatory coefficient of equation vi, in normalized units.
    % 'drift': xi_R = -D_B/D_R (Eq. 25), variance by the delta method (Eq. 26-27).
    % 'ls':    xi_R = least-squares fit of the Hill column to the residual.
    % Both carry the sign bound xi_R >= 0 (the direction of regulation is known).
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

function xi = stlsq_bounded(Theta, dxdt, lb, ub, lambda, keep)
    % sequentially thresholded least squares with lsqlin bounds; columns in
    % keep are never thresholded
    o = optimoptions('lsqlin', 'Display', 'none');
    active = true(size(Theta, 2), 1);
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

function [score, Xi] = nullcline_score(off, t, X, dXdt, libfun_kn, dvar, tau, k0, n, lbH, ubH, lambda, keepv)
    % bounded SINDy on data shifted by off; fit on the first 70% of the rows,
    % score on the last 30%
    Th = libfun_kn(X(:,1) + off(1), X(:,2) + off(2), get_delayed(t, X(:,dvar), tau) + off(dvar), k0, n);
    N = size(Th, 1);  tr = 1:round(0.7*N);  va = round(0.7*N)+1:N;
    Xi = zeros(size(Th, 2), size(dXdt, 2));
    for v = 1:size(dXdt, 2), Xi(:,v) = stlsq_bounded(Th(tr,:), dXdt(tr,v), lbH{v}, ubH{v}, lambda, nonzeros(keepv(v))); end
    res = dXdt(va,:) - Th(va,:)*Xi;
    R2  = 1 - sum(res.^2, 'all') / max(sum((dXdt(va,:) - mean(dXdt(va,:), 1)).^2, 'all'), 1e-8);
    score = (1 - R2) + 0.01*nnz(Xi);
end

function [W, k0, n] = sr3_fit(t, X, dXdt, libfun_kn, dvar, tau, lbH, ubH, rv, lambda, sr3, fixed, k0_fix, n_fix)
    % relax-and-split: bounded least squares pulled toward a sparse copy W,
    % hard threshold on W (Hill exempt in its equation), and, unless fixed,
    % a nonlinear least-squares update of the Hill parameters (K0, n)
    nu = 0.05;  ts = vecnorm(dXdt, 2, 1);  d = get_delayed(t, X(:,dvar), tau);
    if fixed, k0 = k0_fix;  n = n_fix; else, k0 = sr3.start(1);  n = sr3.start(2); end
    lo = optimoptions('lsqlin', 'Display', 'none');
    no = optimoptions('lsqnonlin', 'Display', 'off', 'MaxIterations', 60);
    p = numel(lbH{1});  W = zeros(p, numel(lbH));
    for outer = 1:15
        Th  = libfun_kn(X(:,1), X(:,2), d, k0, n);
        csS = vecnorm(Th, 2, 1);  csS = max(csS, 1e-3*median(csS));   % colscale floor
        ThN = Th ./ csS;  Xi = zeros(size(W));
        for v = 1:numel(lbH)
            xiN = lsqlin([ThN; eye(p)/sqrt(nu)], [dXdt(:,v)/ts(v); (W(:,v).*csS'/ts(v))/sqrt(nu)], ...
                         [], [], [], [], lbH{v}.*csS/ts(v), ubH{v}.*csS/ts(v), [], lo);
            Xi(:,v) = xiN * ts(v) ./ csS';
        end
        W = Xi;  W(abs(W) < lambda) = 0;  W(p,rv) = Xi(p,rv);
        if fixed, continue; end
        best = inf;  starts = [k0, n; sr3.p_lb + rand(3,2).*(sr3.p_ub - sr3.p_lb)];
        for s = 1:size(starts, 1)
            [q, cost] = lsqnonlin(@(q) sr3_residual(q, X, d, dXdt, Xi, libfun_kn), starts(s,:), sr3.p_lb, sr3.p_ub, no);
            if cost < best, best = cost;  k0 = q(1);  n = q(2); end
        end
    end
end

function res = sr3_residual(q, X, d, dXdt, Xi, libfun_kn)
    % model residual with Hill parameters q = [K0, n]; the last entry keeps
    % the Hill column from vanishing
    Th  = libfun_kn(X(:,1), X(:,2), d, q(1), q(2));
    res = [reshape(Th*Xi - dXdt, [], 1); 5/max(norm(Th(:,end)), 1e-6)];
end

function sh = hill_share(Theta, xi, h)
    % share of the equation's mean production carried by the Hill term
    contrib = xi' .* mean(Theta, 1);
    pos = contrib(contrib > 0);
    sh = 0;  if ~isempty(pos), sh = max(contrib(h), 0) / sum(pos); end
end

function X = simulate(Xi, libfun, t, Xdata, dvar, tau, dt, T, off)
    % delay-aware Euler step from the first data point; the measured delayed
    % variable is the history for t < tau; off is a state offset of the library
    N = round(T/dt) + 1;  L = round(tau/dt);
    X = nan(N, 2);  X(1,:) = Xdata(1,:);
    for k = 2:N
        if k-1-L >= 1, d = X(k-1-L, dvar); else, d = interp1(t, Xdata(:,dvar), max((k-2)*dt - tau, 0)); end
        X(k,:) = X(k-1,:) + dt * (libfun(X(k-1,1) + off(1), X(k-1,2) + off(2), d + off(dvar)) * Xi);
        if any(~isfinite(X(k,:))) || any(abs(X(k,:)) > 1e3), X(k:end,:) = NaN;  break; end
    end
end

function s = score_model(Xsim, Xd, dt, osc_frac)
    % behaviour of a free-running model against the data window
    W = Xsim(1:size(Xd,1), :);
    s.rmse    = sqrt(mean((W - Xd).^2, 1));
    s.rel     = vecnorm(W - Xd) ./ vecnorm(Xd);
    s.rel_sys = norm(W - Xd, 'fro') / norm(Xd, 'fro');       % system-wide, both variables
    s.level   = mean(W, 1) ./ mean(Xd, 1) - 1;
    s.amp     = std(W, 0, 1) ./ std(Xd, 0, 1);
    late      = Xsim(round(end/2):end, :);
    s.sustained = all(isfinite(late(:))) && all(std(late, 0, 1) > osc_frac * std(Xd, 0, 1));
    s.period = NaN;  s.lag = NaN;
    if isequal(Xsim, Xd), late = Xd; end                    % the data themselves: whole window
    if s.sustained || isequal(Xsim, Xd)
        u = late(:,1) - mean(late(:,1));  w = late(:,2) - mean(late(:,2));
        [ac, lg] = xcorr(u, min(round(20/dt), numel(u) - 1), 'coeff');     % period: first
        ac = ac(lg > 0);  lg = lg(lg > 0);  z = find(ac < 0, 1);           % autocorrelation peak
        if ~isempty(z), [~, i] = max(ac(z:end));  s.period = lg(z + i - 1) * dt; end
        [cc, lags] = xcorr(w, u, round(6/dt), 'coeff');
        cc(lags < 0) = -inf;  [~, ix] = max(cc);  s.lag = lags(ix) * dt;
    end
end

function [period, gain] = linear_mode(Xi, libfun, dvar, tau, scale)
    % Oscillatory mode of the model linearized at its fixed point:
    % det(s I - A - B exp(-s tau)) = 0, A = dF/dz, B = dF/dz(t - tau).
    % Returns the period 2 pi / imag(s) and the amplitude multiplier per
    % period exp(real(s) period) of the complex root with the largest real
    % part (NaN if there is none).
    period = NaN;  gain = NaN;
    rhs = @(z, d) libfun(z(1), z(2), d) * Xi;
    o = optimoptions('lsqnonlin', 'Display', 'off');
    best = inf;  zs = [NaN NaN];
    for a = [0.3 1 2]
        for b = [0.3 1 2]
            [z, r] = lsqnonlin(@(z) rhs(z, z(dvar))', [a b] .* scale, [0 0], 10*scale, o);
            if r < best, best = r;  zs = z; end
        end
    end
    if best > 1e-10 * max(1, max(scale))^2, return; end
    h = 1e-6 * max(1, max(scale));  A = zeros(2);  B = zeros(2);
    for j = 1:2
        e = zeros(1, 2);  e(j) = h;
        A(:,j) = (rhs(zs + e, zs(dvar)) - rhs(zs - e, zs(dvar)))' / (2*h);
    end
    B(:,dvar) = (rhs(zs, zs(dvar) + h) - rhs(zs, zs(dvar) - h))' / (2*h);
    ce = @(s) det((s(1) + 1i*s(2))*eye(2) - A - B*exp(-(s(1) + 1i*s(2))*tau));
    found = [];
    for re0 = [-2 -1 -0.3 0 0.3]
        for im0 = [0.5 1 1.5 2.5 4]
            [s, r] = lsqnonlin(@(s) [real(ce(s)); imag(ce(s))], [re0 im0], [], [], o);
            if r < 1e-12 && abs(s(2)) > 1e-3, found(end+1) = s(1) + 1i*abs(s(2)); end %#ok<AGROW>
        end
    end
    if isempty(found), return; end
    [~, k] = max(real(found));
    period = 2*pi / imag(found(k));
    gain   = exp(real(found(k)) * period);
end
