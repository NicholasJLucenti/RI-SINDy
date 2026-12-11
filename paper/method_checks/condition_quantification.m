%% Conditioning and coefficient accuracy with and without the Hill column (synthetic Hes1)
% dM/dt = -a*M + b/(1 + (P(t - tau)/K0)^n),   dP/dt = c*M - d*P
% Truth n = 6 over 3 whole periods sampled 3 times per period, noise 0-20%, decay prior exact or
% 10% loose. Realizations run in parallel, each on its own substream of a seeded generator.
clear; clc;
addpath(genpath(fullfile(fileparts(mfilename('fullpath')), '..', 'src')));
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'paper', 'shared'));
dt = 0.02;  lambda = 0.05;
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
sr3 = struct('start', [1.5 4], 'p_lb', [0.5 1], 'p_ub', [10 20]);
a = 1.8;  d = 1.8;  K0 = 2.7;
n = 6;  tau = 0.3;  b = 20;  c = 4;      % truth of the synthetic benchmark
pM = [0 0; 1 0; 2 0; 0 1; 0 2];  p = 6;   % library [1, M, M^2, P, P^2] + Hill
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

%% Figure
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

%% Local functions
function Th = lib_eval(pM, m, q, dd, k0, nn)
    Th = [cell2mat(arrayfun(@(k) m.^pM(k,1) .* q.^pM(k,2), 1:size(pM,1), 'UniformOutput', false)), 1 ./ (1 + (max(dd, 0)/k0).^nn)];
end

function [tg, X, dXdt, Xc, per] = twin_sp(a, b, c, d, K0, n, tau, ncyc, sp, dt, noise)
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
